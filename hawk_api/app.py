"""FastAPI app: REST endpoints, the upload page and the MCP endpoint behind one token check.

Run with ``uvicorn --factory hawk_api.app:create_app`` (deploy/start_pod.sh does).
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import time
from contextlib import asynccontextmanager
from urllib.parse import parse_qs

from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response, StreamingResponse
from starlette.middleware.gzip import GZipMiddleware
from mcp.server.transport_security import TransportSecuritySettings

from .agent import AgentService
from .library import DriveBrowser, DriveExporter, ImportManager
from .manhwa import ManhwaManager
from .story import StoryManager
from . import pose_guide
from . import story_source
from .characters import CharacterManager
from .replace import ReplaceManager
from .storyboard import StoryboardManager, compose_sheet, identity_pack, make_film, suggest_shots
from .snapshot import DbSnapshotter
from .auth import bearer, signature_valid, split_path_token, token_matches
from .atlas import AtlasError
from .comfy_client import ComfyError
from .config import Settings
from .image_engines import SettingsError
from .loras import LoraError, default_status, load_config, save_defaults
from .jobs import MODEL_FAMILIES, Conflict, HawkService, NotFound, RequestError, Unavailable, model_family
from .mcp_server import build_mcp
from .prompts import PROMPT_NAMES
from .schemas import (
    AgentMemoryIn, AgentMessageIn, AgentSessionIn, AgentTalkIn, AICredentialCheck, AssetBulk, AssetUpdate, DriveExportSettings, DriveImportIn, ImageEngineSettings,
    ImageRequest, ManhwaCastIn, ManhwaCatalogIn, ManhwaCharacterIn, ManhwaMergeCharactersIn, ManhwaNewCharacterIn, ManhwaContextIn, ManhwaConvertIn, ManhwaMergeIn, ManhwaPipelineIn, ManhwaPlanIn, ManhwaPortraitIn, ManhwaRenderIn, ManhwaSettingsIn, PlanRequest, StoryAutopilotIn, StoryChapterImageIn, StoryChapterPatch, StoryCharacterIn, StoryCharacterPatch, StoryChatIn, StoryImageIn, StoryIn, StoryPatch, PromptIn, RenderModelSettings, VideoLoraDefaults,
    UrlAssetRequest, VideoRequest, LLMSettingsUpdate, StoryboardIn, StoryboardPatch, StoryboardShotIn, StoryboardPanelIn, StoryboardRenderIn,
    IdentityPackIn, StoryPackIn, ComposeSheetIn, StoryboardSuggestIn, StoryboardApproveIn, CharacterIn, CharacterPatch,
    CharacterPackIn, FilmIn, HiddenMessageIn, HiddenShotIn, ManhwaFilmIn, ReplaceRequest
)

#: No token needed: health, the API schema/docs page and the Studio page itself
#: (they contain no data; every API call the Studio makes still needs the token).
PUBLIC_PATHS = {"/healthz", "/docs", "/openapi.json", "/docs/oauth2-redirect", "/studio"}
#: Paths a signed link (?exp=&sig=) may open without the token.
SIGNABLE = re.compile(r"^/(upload|v1/jobs/[^/]+/(video|thumb)|v1/jobs/[^/]+/segments/\d+|v1/assets/[^/]+/file)$")
#: Media is never gzipped (it is already compressed, and ranges must stay intact).
NO_GZIP = ("video/mp4", "video/quicktime", "video/webm", "audio/mpeg", "audio/wav", "audio/x-wav", "audio/mp4", "audio/ogg",
           "image/jpeg", "image/png", "image/webp", "application/octet-stream", "text/event-stream")
CACHE = {"cache-control": "private, max-age=86400"}
UPLOAD_PAGE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static", "upload.html")
STUDIO_PAGE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static", "studio.html")


class AuthMiddleware:
    """Bearer header, /t/<token>/ path prefix, or a signed link -- otherwise 401."""

    def __init__(self, app, token: str):
        self.app = app
        self.token = token

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)

        path = scope.get("path", "")
        path_token, rest = split_path_token(path)
        if path_token is not None:
            if not token_matches(self.token, path_token):
                return await self._deny(send)
            scope = dict(scope, path=rest, raw_path=rest.encode("utf-8"))
            return await self.app(scope, receive, send)

        if path in PUBLIC_PATHS or path.startswith("/.well-known/"):
            # Connector apps probe /.well-known/oauth-* first; a 401 there makes them
            # demand OAuth credentials. Let it through so the app answers 404: no OAuth.
            return await self.app(scope, receive, send)

        headers = {key.decode("latin-1").lower(): value.decode("latin-1") for key, value in scope.get("headers", [])}
        if token_matches(self.token, bearer(headers.get("authorization"))):
            return await self.app(scope, receive, send)

        if SIGNABLE.match(path):
            query = parse_qs(scope.get("query_string", b"").decode("utf-8"))
            if signature_valid(self.token, path, (query.get("exp") or [None])[0], (query.get("sig") or [None])[0]):
                return await self.app(scope, receive, send)

        return await self._deny(send)

    @staticmethod
    async def _deny(send):
        body = json.dumps({"error": "Missing or invalid token. Send 'Authorization: Bearer <token>', use a /t/<token>/ URL, or a fresh signed link."}).encode()
        # No WWW-Authenticate header on purpose: MCP clients treat it as the start of an
        # OAuth flow, and this API authenticates with the token in the header or URL instead.
        await send({"type": "http.response.start", "status": 401,
                    "headers": [(b"content-type", b"application/json")]})
        await send({"type": "http.response.body", "body": body})


def create_app(settings: Settings | None = None, service: HawkService | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    service = service or HawkService(settings)
    drive = DriveBrowser(settings.drive_root)
    imports = ImportManager(service, drive)
    manhwa = ManhwaManager(service)
    stories = StoryManager(service)
    boards = StoryboardManager(service)
    characters = CharacterManager(service)
    boards.characters = characters
    replacer = ReplaceManager(service, characters)
    manhwa.boards = boards  # a chapter's live-action film goes through the engine
    stories.boards = boards  # a chapter's storyboard is a board
    exporter = DriveExporter(service, drive)
    service.drive_exporter = exporter  # generated images are copied into Drive like finished renders
    service.render_done_hooks.append(exporter.schedule)
    mcp = build_mcp(service, drive=drive, imports=imports, manhwa=manhwa, stories=stories, boards=boards,
                    characters=characters, replacer=replacer)
    mcp_app = mcp.streamable_http_app(
        streamable_http_path="/mcp",
        stateless_http=True,
        json_response=True,
        # The token middleware authenticates every request; the pod proxy's host name varies.
        transport_security=TransportSecuritySettings(enable_dns_rebinding_protection=False),
    )

    agent = AgentService(service, mcp)
    agent.characters = characters  # a chat character with no pictures borrows their library pictures
    snapshots = DbSnapshotter(exporter)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        await service.start()
        await agent.start()
        await snapshots.start()
        # An autopilot the last runtime was in the middle of carries on once ComfyUI answers.
        resume = asyncio.create_task(manhwa.resume_pipelines())
        resume_stories = asyncio.create_task(stories.resume())
        resume_boards = asyncio.create_task(boards.resume())
        resume_replace = asyncio.create_task(replacer.resume())
        try:
            async with mcp.session_manager.run():
                yield
        finally:
            # In a finally: a shutdown that skipped these would also skip the last snapshot, which is
            # the one copy that matters when a Colab runtime is going away.
            resume.cancel()
            resume_stories.cancel()
            resume_boards.cancel()
            resume_replace.cancel()
            await replacer.stop()
            await imports.stop()
            await manhwa.stop()
            await stories.stop()
            await exporter.stop()
            await agent.stop()
            await service.stop()
            await snapshots.stop()  # last, so nothing is still writing to the database

    app = FastAPI(
        title="Hawk MiniMax H3 Director API",
        version="0.1.0",
        description="Plan and render long MiniMax H3 videos with native audio. Auth: Bearer token, /t/<token>/ prefix, or signed links.",
        lifespan=lifespan,
    )
    app.state.service = service
    app.state.agent = agent
    app.state.manhwa = manhwa
    app.state.stories = stories
    app.state.boards = boards
    app.state.characters = characters
    app.state.snapshots = snapshots

    @app.exception_handler(RequestError)
    async def _request_error(_request, exc: RequestError):
        return JSONResponse({"error": str(exc), "details": exc.details}, status_code=422)

    @app.exception_handler(NotFound)
    async def _not_found(_request, exc: NotFound):
        return JSONResponse({"error": str(exc)}, status_code=404)

    @app.exception_handler(Conflict)
    async def _conflict(_request, exc: Conflict):
        return JSONResponse({"error": str(exc)}, status_code=409)

    @app.exception_handler(Unavailable)
    async def _unavailable(_request, exc: Unavailable):
        return JSONResponse({"error": str(exc)}, status_code=503)

    # Errors that used to escape as a bare 500 with no reason: say what failed, so Studio and the notebook can show it.
    @app.exception_handler(ComfyError)
    async def _comfy_error(_request, exc: ComfyError):
        return JSONResponse({"error": f"ComfyUI: {exc}"}, status_code=503)

    @app.exception_handler(LoraError)
    async def _lora_error(_request, exc: LoraError):
        return JSONResponse({"error": str(exc)}, status_code=422)

    @app.exception_handler(AtlasError)
    async def _model_error(_request, exc: AtlasError):
        return JSONResponse({"error": str(exc)}, status_code=502)

    # ------------------------------------------------------------- info

    @app.get("/healthz", tags=["info"])
    async def healthz():
        health = await service.health()
        return JSONResponse(health, status_code=200 if health["ok"] else 503)

    @app.get("/v1/options", tags=["info"])
    async def options():
        return await service.options()

    # ----------------------------------------------------------- assets

    async def _store_uploads(files: list[UploadFile], collection: str | None = None, tags: str | None = None) -> dict:
        limit = settings.max_upload_mb * 1024 * 1024
        assets, stored = [], []
        for upload in files:
            if upload.size is not None and upload.size > limit:
                raise RequestError(f"{upload.filename} is larger than {settings.max_upload_mb} MB.")
            asset = await service.add_asset(upload.filename or "upload", upload.file, upload.content_type, upload.size,
                                            collection=collection, tags=tags)
            stored.append(asset)
            assets.append(service.asset_view(asset))
        # Studio and the upload page (the link MCP clients hand out) both come through here.
        return {"assets": assets, "saving_to_drive": service.back_up_uploads(stored)}

    @app.post("/v1/assets", tags=["assets"], status_code=201)
    async def upload_assets(
        files: list[UploadFile] = File(..., description="One or more image, audio or video files."),
        collection: str | None = Form(None, description="Collection for these files (default Uploads)."),
        tags: str | None = Form(None, description="Comma-separated tags."),
    ):
        return await _store_uploads(files, collection, tags)

    @app.post("/v1/assets/from-url", tags=["assets"], status_code=201)
    async def asset_from_url(body: UrlAssetRequest):
        return service.asset_view(await service.add_asset_from_url(body.url, body.filename))

    @app.get("/v1/assets", tags=["assets"])
    async def list_assets(limit: int = 100, by: str = "", session: str = ""):
        """by: a character's name or member id, for their camera roll. session: only what a chat made."""
        return {"assets": [service.asset_view(asset) for asset in service.list_assets(limit, by=by, session=session)]}

    @app.get("/v1/library", tags=["assets"])
    async def library(kind: str | None = None, collection: str | None = None, tag: str | None = None, q: str | None = None,
                      limit: int = 200, offset: int = 0):
        page = await asyncio.to_thread(service.library_page, kind=kind, collection=collection, tag=tag, query=q,
                                       limit=min(limit, 1000), offset=offset)
        return {"assets": [service.asset_view(a) for a in page["items"]], "total": page["total"],
                "collections": page["collections"], "tags": page["tags"]}

    @app.patch("/v1/assets/{asset_id}", tags=["assets"])
    async def update_asset(asset_id: str, body: AssetUpdate):
        return service.asset_view(service.update_asset(asset_id, collection=body.collection, tags=body.tags,
                                                       add_tags=body.add_tags, remove_tags=body.remove_tags,
                                                       filename=body.filename, generated_from=body.generated_from))

    @app.get("/v1/assets/{asset_id}/provenance", tags=["assets"])
    async def asset_provenance(asset_id: str):
        """Where an image came from, as the content checks see it: whether it counts as an uploaded photo,
        which ancestors make it one, and whether its origin has been corrected."""
        return service.provenance(asset_id)

    @app.post("/v1/assets/{asset_id}/person-check", tags=["assets"])
    async def person_check(asset_id: str, force: bool = False):
        """Ask the vision model whether an uploaded image shows a real, identifiable person (a visible face).
        One that does not -- a faceless garment shot, a product, a background -- stops counting as a photo of
        someone. Runs on its own the first time an upload is used as a reference; ?force=true asks again."""
        return await service.person_check(asset_id, force=force)

    @app.post("/v1/assets/{asset_id}/verify-ai-credential", tags=["assets"])
    async def verify_ai_credential(asset_id: str, body: AICredentialCheck | None = None):
        """Record an AI image made elsewhere (e.g. by Nano Banana) as generated, from the C2PA content credential
        its maker signed into the file, so upload rules stop applying to it. made_from names the library images
        it was made from, when its credential lists inputs. Undo with PATCH generated_from=""."""
        return await service.verify_ai_credential(asset_id, made_from=(body.made_from if body else None))

    @app.post("/v1/assets/{asset_id}/restore-record", tags=["assets"])
    async def restore_asset_record(asset_id: str, undo: bool = False):
        """Rebuild the history of a generated image deleted before deletes kept one, from its copy in the
        Drive image export, so images made from it stop counting as uploads. ?undo=true removes it again."""
        return service.restore_record(asset_id, undo=undo)

    @app.delete("/v1/assets/{asset_id}", tags=["assets"])
    async def delete_asset(asset_id: str):
        service.delete_asset(asset_id)
        return {"deleted": [asset_id]}

    @app.post("/v1/assets/bulk", tags=["assets"])
    async def bulk_assets(body: AssetBulk):
        done, errors = [], []
        for asset_id in body.ids:
            try:
                if body.action == "delete":
                    service.delete_asset(asset_id)
                elif body.action == "move":
                    if not (body.collection or "").strip():
                        raise RequestError("Give a collection to move to.")
                    service.update_asset(asset_id, collection=body.collection)
                elif body.action == "tag":
                    service.update_asset(asset_id, add_tags=body.tags)
                else:
                    service.update_asset(asset_id, remove_tags=body.tags)
                done.append(asset_id)
            except (NotFound, RequestError) as exc:
                errors.append(f"{asset_id}: {exc}")
        return {"action": body.action, "done": done, "errors": errors}

    @app.get("/v1/drive", tags=["assets"])
    async def drive_browse(path: str = ""):
        if not drive.available:
            return {"available": False, "root": settings.drive_root,
                    "hint": "Mount Google Drive in the Colab notebook: from google.colab import drive; drive.mount('/content/drive')"}
        return drive.browse(path)

    @app.post("/v1/drive/import", tags=["assets"], status_code=202)
    async def drive_import(body: DriveImportIn):
        return await imports.start(body.paths, recursive=body.recursive, collection=body.collection, tags=body.tags)

    @app.get("/v1/imports", tags=["assets"])
    async def imports_recent():
        return {"imports": imports.recent()}

    @app.get("/v1/imports/{import_id}", tags=["assets"])
    async def import_status(import_id: str):
        return imports.get(import_id)

    # ------------------------------------------------------------- manhwa catalogue

    @app.post("/v1/manhwa/runs", tags=["manhwa"], status_code=202)
    async def manhwa_start(body: ManhwaCatalogIn):
        """Catalogue a chapter (and, with follow_next, the chapters after it). Poll GET /v1/manhwa/runs/{id}."""
        return await manhwa.start(body.url, body.series, body.chapter, cookies=body.cookies,
                                  follow_next=body.follow_next, max_chapters=body.max_chapters)

    @app.get("/v1/manhwa/runs", tags=["manhwa"])
    async def manhwa_runs():
        return {"runs": manhwa.recent()}

    @app.get("/v1/manhwa/runs/{run_id}", tags=["manhwa"])
    async def manhwa_run(run_id: str):
        return manhwa.get(run_id)

    @app.post("/v1/manhwa/runs/{run_id}/cancel", tags=["manhwa"])
    async def manhwa_cancel(run_id: str):
        """Stop after the chapter being catalogued now."""
        return manhwa.cancel(run_id)

    @app.get("/v1/manhwa/series", tags=["manhwa"])
    async def manhwa_series():
        return {"series": manhwa.store.series()}

    @app.get("/v1/manhwa/chapters", tags=["manhwa"])
    async def manhwa_chapters(series: str = ""):
        return {"chapters": manhwa.store.list_chapters(series)}

    @app.get("/v1/manhwa/chapters/{chapter_id}", tags=["manhwa"])
    async def manhwa_chapter(chapter_id: str):
        return manhwa.chapter_view(chapter_id)

    @app.delete("/v1/manhwa/series", tags=["manhwa"])
    async def manhwa_delete(name: str, chapter_id: str = "", images: bool = True):
        """Delete a series (or one chapter of it) from the catalogue; images=true also deletes its downloaded
        pages, cut panels and the photographs made from them. Rendered videos are kept. Runs and conversions
        working on it are cancelled first."""
        return await manhwa.delete(name, chapter_id, images=images)

    @app.post("/v1/manhwa/chapters/{chapter_id}/film", tags=["manhwa"], status_code=202)
    async def manhwa_film(chapter_id: str, body: ManhwaFilmIn):
        """The chapter as a live-action film through the film engine: panels to live-action Seedream Flash sheets
        ($0.018 per 8, with the cast's portraits), checked, then filmed -- after approval on the Storyboard page
        (review ask, the default) or straight away (auto)."""
        return await manhwa.make_film(chapter_id, **body.model_dump())

    @app.post("/v1/manhwa/chapters/{chapter_id}/convert", tags=["manhwa"], status_code=202)
    async def manhwa_convert(chapter_id: str, body: ManhwaConvertIn):
        """Turn the chapter's panels into photographs with Qwen Image 2.1 on this GPU (newest Anime2Real LoRA
        from models/loras). Poll GET /v1/manhwa/conversions/{id}."""
        return await manhwa.convert(chapter_id, tile_ids=body.tile_ids,
                                    loras=[l.model_dump() for l in body.loras] if body.loras else None,
                                    prompt=body.prompt, realism=body.realism, age_slider=body.age_slider,
                                    max_panels=body.max_panels, plan_after=body.plan_after, analyze=body.analyze,
                                    prompt_model=body.prompt_model, steps=body.steps, cfg=body.cfg,
                                    negative=body.negative, qa=body.qa, qa_retries=body.qa_retries,
                                    skip_done=body.skip_done)

    @app.post("/v1/manhwa/pipelines", tags=["manhwa"], status_code=202)
    async def manhwa_pipeline(body: ManhwaPipelineIn):
        """Autopilot: catalogue the chapter(s) at url, make their photographs, plan and render their videos, with
        the saved Photograph and Video settings. Poll GET /v1/manhwa/pipelines/{id}."""
        return await manhwa.start_pipeline(body.url, body.series, body.chapter, cookies=body.cookies,
                                           follow_next=body.follow_next, max_chapters=body.max_chapters,
                                           context=body.context.model_dump() if body.context else None,
                                           render=body.render)

    @app.get("/v1/manhwa/pipelines", tags=["manhwa"])
    async def manhwa_pipelines():
        return {"pipelines": manhwa.recent_pipelines()}

    @app.get("/v1/manhwa/pipelines/{pipeline_id}", tags=["manhwa"])
    async def manhwa_pipeline_get(pipeline_id: str):
        return manhwa.pipeline(pipeline_id)

    @app.post("/v1/manhwa/pipelines/{pipeline_id}/cancel", tags=["manhwa"])
    async def manhwa_pipeline_cancel(pipeline_id: str):
        """Stop the autopilot and the step it is on. Videos already queued keep rendering; cancel them in Jobs."""
        return await manhwa.cancel_pipeline(pipeline_id)

    @app.post("/v1/manhwa/chapters/{chapter_id}/render", tags=["manhwa"], status_code=202)
    async def manhwa_render(chapter_id: str, body: ManhwaRenderIn):
        """Render every finished video plan of the chapter, one video job per plan part. Plans still being written
        come back in not_ready; parts already rendering or rendered are skipped unless force."""
        return await manhwa.render_chapter(chapter_id, parts=body.parts, force=body.force, settings=body.settings)

    @app.post("/v1/manhwa/chapters/{chapter_id}/merge", tags=["manhwa"])
    async def manhwa_merge(chapter_id: str, body: ManhwaMergeIn):
        """Join the chapter's rendered parts, in order, into one video in Media (manhwa/<series>/<chapter>), copied
        to Drive like other renders. Stream copy when the parts match. 422 while a part is still rendering."""
        return await manhwa.merge_chapter(chapter_id, force=body.force)

    @app.post("/v1/manhwa/chapters/{chapter_id}/context/draft", tags=["manhwa"])
    async def manhwa_context_draft(chapter_id: str):
        """A scene context drafted from the chapter's catalogue (summary, cast, scenes). Not saved: PUT it to keep it."""
        return {"chapter_id": chapter_id, "context": await manhwa.draft_context(chapter_id)}

    @app.get("/v1/manhwa/chapters/{chapter_id}/subtitles.srt", tags=["manhwa"])
    async def manhwa_subtitles(chapter_id: str, download: int = 0):
        """The chapter film's subtitles, from the catalogue's dialogue timed by the renders' scripts."""
        disposition = "attachment" if download else "inline"
        return Response(manhwa.subtitles(chapter_id), media_type="application/x-subrip; charset=utf-8",
                        headers={"content-disposition": f'{disposition}; filename="chapter_{chapter_id}.srt"'})

    @app.put("/v1/manhwa/chapters/{chapter_id}/context", tags=["manhwa"])
    async def manhwa_context(chapter_id: str, body: ManhwaContextIn):
        """The chapter's scene context (characters, setting, action, one continuous scene), used by every panel
        prompt and the chapter's video plans. Empty fields clear it."""
        return manhwa.set_context(chapter_id, body.model_dump())

    @app.get("/v1/manhwa/settings", tags=["manhwa"])
    async def manhwa_settings():
        """The Manhwa page's Qwen Image 2.1 settings, the LoRAs "automatic" would pick now, and the installed ones."""
        return await manhwa.settings_view()

    @app.put("/v1/manhwa/settings", tags=["manhwa"])
    async def manhwa_settings_put(body: ManhwaSettingsIn):
        manhwa.save_settings(body.model_dump(exclude_unset=True))
        return await manhwa.settings_view()

    @app.post("/v1/manhwa/chapters/{chapter_id}/plan", tags=["manhwa"], status_code=202)
    async def manhwa_plan(chapter_id: str, body: ManhwaPlanIn):
        """Story-planner jobs for the chapter's photographs: one per nine photographs, one segment each, the
        dialogue spoken word for word. Render a finished one with POST /v1/videos {plan_job_id}."""
        return await manhwa.plan_chapter(chapter_id, aspect_ratio=body.aspect_ratio,
                                         segment_seconds=body.segment_seconds, model=body.model)

    @app.get("/v1/manhwa/conversions", tags=["manhwa"])
    async def manhwa_conversions():
        return {"conversions": manhwa.recent_conversions()}

    @app.get("/v1/manhwa/conversions/{conversion_id}", tags=["manhwa"])
    async def manhwa_conversion(conversion_id: str):
        return manhwa.conversion(conversion_id)

    @app.post("/v1/manhwa/conversions/{conversion_id}/cancel", tags=["manhwa"])
    async def manhwa_conversion_cancel(conversion_id: str):
        """Stop after the panel being converted now. Images already made are kept."""
        return manhwa.cancel_conversion(conversion_id)

    @app.get("/v1/manhwa/search", tags=["manhwa"])
    async def manhwa_search(q: str, series: str = "", limit: int = 30):
        return {"results": manhwa.search(q, series, limit)}

    @app.post("/v1/manhwa/cast", tags=["manhwa"], status_code=202)
    async def manhwa_cast(body: ManhwaCastIn):
        """Make photoreal portraits of a series' main characters, used as references so faces stay the same.
        Poll GET /v1/manhwa/cast-runs/{id}."""
        return await manhwa.make_cast(body.series, names=body.names or None, force=body.force,
                                      source_asset_id=body.source_asset_id)

    @app.get("/v1/manhwa/cast-runs/{run_id}", tags=["manhwa"])
    async def manhwa_cast_run(run_id: str):
        return manhwa.cast_run(run_id)

    @app.put("/v1/manhwa/cast/portrait", tags=["manhwa"])
    async def manhwa_cast_portrait(body: ManhwaPortraitIn):
        """Choose (or with asset_id null, remove) a character's portrait. An uploaded photo of a real, identifiable
        person is refused."""
        return await manhwa.assign_portrait(body.series, body.name, body.asset_id)

    @app.patch("/v1/manhwa/characters", tags=["manhwa"])
    async def manhwa_character_edit(body: ManhwaCharacterIn):
        """Edit a character: rename, describe, set the role (cast / extra / narrator / hidden), aliases."""
        return manhwa.edit_character(body.series, body.name, new_name=body.new_name, appearance=body.appearance,
                                     role=body.role, aliases=body.aliases)

    @app.post("/v1/manhwa/characters", tags=["manhwa"], status_code=201)
    async def manhwa_character_add(body: ManhwaNewCharacterIn):
        return manhwa.add_character(body.series, body.name, body.appearance, body.role)

    @app.post("/v1/manhwa/characters/merge", tags=["manhwa"])
    async def manhwa_character_merge(body: ManhwaMergeCharactersIn):
        """Fold duplicate characters into one; their names become aliases."""
        return manhwa.merge_characters(body.series, body.keep, body.merge)

    @app.get("/v1/manhwa/characters", tags=["manhwa"])
    async def manhwa_characters(series: str):
        return {"characters": manhwa.characters(series)}

    # ------------------------------------------------------------- story

    @app.get("/v1/stories", tags=["story"])
    async def story_list():
        return {"stories": stories.list_stories()}

    @app.post("/v1/stories", tags=["story"], status_code=201)
    async def story_create(body: StoryIn):
        return stories.create_story(body.title, body.premise, body.style)

    @app.get("/v1/stories/{story_id}", tags=["story"])
    async def story_get(story_id: str):
        return stories.view(story_id)

    @app.patch("/v1/stories/{story_id}", tags=["story"])
    async def story_patch(story_id: str, body: StoryPatch):
        return stories.update_story(story_id, title=body.title, premise=body.premise, style=body.style,
                                    settings=body.settings)

    @app.delete("/v1/stories/{story_id}", tags=["story"])
    async def story_delete(story_id: str):
        """The story, its chat and chapters. Its videos and main film stay in Media."""
        return await stories.delete_story(story_id)

    @app.post("/v1/stories/{story_id}/source", tags=["story"])
    async def story_source_import(story_id: str, file: UploadFile = File(..., description="Your novel: .pdf, .txt or .md.")):
        """Your own story as the source: split at its chapter headings, then read in the background for the cast and
        a summary (GET /v1/stories/{id} -> source.status). Draft chapter (or the autopilot) makes each part a
        chapter, keeping its events and dialogue. A new upload replaces the old text."""
        data = await file.read(story_source.MAX_BYTES + 1)
        return await stories.import_source(story_id, file.filename or "story.pdf", data)

    @app.delete("/v1/stories/{story_id}/source", tags=["story"])
    async def story_source_drop(story_id: str):
        """Forget the imported text. Chapters already drafted from it stay."""
        return stories.drop_source(story_id)

    @app.post("/v1/stories/{story_id}/characters", tags=["story"], status_code=201)
    async def story_character_add(story_id: str, body: StoryCharacterIn):
        return stories.add_character(story_id, body.name, body.description, body.role)

    @app.patch("/v1/stories/{story_id}/characters", tags=["story"])
    async def story_character_edit(story_id: str, body: StoryCharacterPatch):
        return stories.edit_character(story_id, body.name, new_name=body.new_name, description=body.description,
                                      role=body.role)

    @app.delete("/v1/stories/{story_id}/characters", tags=["story"])
    async def story_character_remove(story_id: str, name: str):
        return stories.remove_character(story_id, name)

    @app.put("/v1/stories/{story_id}/characters/image", tags=["story"])
    async def story_character_image(story_id: str, body: StoryImageIn):
        """A character's picture from Media. A picture of (or made from a photo of) a real person is refused."""
        return await stories.set_character_image(story_id, body.name, body.asset_id, add=body.add)

    @app.get("/v1/stories/{story_id}/messages", tags=["story"])
    async def story_messages(story_id: str):
        return {"messages": stories.messages(story_id)}

    @app.post("/v1/stories/{story_id}/messages", tags=["story"])
    async def story_chat(story_id: str, body: StoryChatIn):
        """Your idea; the co-writer's answer (Gemma 4 31B, then DeepSeek V4.1 Flash, then Kimi K2.6) is written in the
        background and appears in GET .../messages -- a slow model must not outlast the tunnel's 100 s."""
        return stories.start_chat(story_id, body.text, body.attachments)

    @app.post("/v1/stories/{story_id}/chapters/draft", tags=["story"], status_code=202)
    async def story_draft(story_id: str):
        """The chat since the last chapter, written up as the next chapter's scenes (an editable draft), in the
        background: the chapter appears in GET /v1/stories/{id}. A second request while one runs is refused."""
        return stories.start_draft(story_id)

    @app.post("/v1/stories/{story_id}/autopilot", tags=["story"], status_code=202)
    async def story_autopilot(story_id: str, body: StoryAutopilotIn):
        """From the premise: outline the next chapters and the cast, make the cast's pictures, then draft each
        chapter and make its video, appended to the main film. Progress in GET /v1/stories/{id} (autopilot)."""
        return stories.start_autopilot(story_id, chapters=body.chapters, portraits=body.portraits, videos=body.videos)

    @app.post("/v1/stories/{story_id}/autopilot/stop", tags=["story"])
    async def story_autopilot_stop(story_id: str):
        return await stories.stop_autopilot(story_id)

    @app.patch("/v1/stories/{story_id}/chapters/{chapter_id}", tags=["story"])
    async def story_chapter_edit(story_id: str, chapter_id: str, body: StoryChapterPatch):
        return stories.edit_chapter(story_id, chapter_id, title=body.title, summary=body.summary, scenes=body.scenes,
                                    images=body.images)

    @app.post("/v1/stories/{story_id}/chapters/{chapter_id}/images", tags=["story"])
    async def story_chapter_image(story_id: str, chapter_id: str, body: StoryChapterImageIn):
        return await stories.add_chapter_image(story_id, chapter_id, body.asset_id, body.label)

    @app.delete("/v1/stories/{story_id}/chapters/{chapter_id}", tags=["story"])
    async def story_chapter_delete(story_id: str, chapter_id: str):
        return stories.delete_chapter(story_id, chapter_id)

    @app.post("/v1/stories/{story_id}/chapters/{chapter_id}/video", tags=["story"], status_code=202)
    async def story_chapter_video(story_id: str, chapter_id: str, redo: bool = False):
        """Plan, render and append the chapter to the main film, with no stops. redo=true replaces its video."""
        return stories.make_video(story_id, chapter_id, redo=redo)

    @app.post("/v1/stories/{story_id}/chapters/{chapter_id}/storyboard", tags=["story"], status_code=202)
    async def story_chapter_storyboard(story_id: str, chapter_id: str):
        """Draw the chapter's scenes as a storyboard (Seedream Flash, $0.018 per 8 scenes) with the cast's pictures;
        once drawn, Make video opens each scene on its panel. The board is on the Storyboard page to fix panels."""
        return stories.make_storyboard(story_id, chapter_id)

    @app.delete("/v1/stories/{story_id}/chapters/{chapter_id}/storyboard", tags=["story"])
    async def story_chapter_storyboard_drop(story_id: str, chapter_id: str):
        return stories.drop_storyboard(story_id, chapter_id)

    @app.post("/v1/stories/{story_id}/characters/pack", tags=["story"])
    async def story_character_pack(story_id: str, body: StoryPackIn):
        """The character's identity pack (front, back, side, face); the front view and face become their pictures."""
        return await stories.identity_pack(story_id, body.name, anatomy=body.anatomy)

    @app.post("/v1/stories/{story_id}/film", tags=["story"])
    async def story_film(story_id: str):
        """Rebuild the main film from every chapter with a finished video."""
        return {"film": await stories.rebuild_film(story_id)}

    @app.get("/v1/stories/{story_id}/film.srt", tags=["story"])
    async def story_subtitles(story_id: str):
        return Response(stories.subtitles(story_id), media_type="application/x-subrip; charset=utf-8",
                        headers={"content-disposition": f'attachment; filename="story_{story_id}.srt"'})

    # ------------------------------------------------------------- storyboards

    @app.get("/v1/storyboards", tags=["storyboard"])
    async def board_list():
        return {"storyboards": boards.list()}

    @app.post("/v1/storyboards", tags=["storyboard"], status_code=202)
    async def board_create(body: StoryboardIn):
        """A board: the shots are drawn in the background as Seedream Flash sheets ($0.018 per 8 shots), then cut
        into panels. Poll GET /v1/storyboards/{id} until status is ready."""
        return boards.create(title=body.title, character=body.character, identity_asset_ids=body.identity_asset_ids,
                             shots=body.shots, aspect_ratio=body.aspect_ratio, style=body.style, motions=body.motions,
                             draw=body.draw, panel_asset_ids=body.panel_asset_ids, sheet_asset_id=body.sheet_asset_id,
                             sheet_columns=body.sheet_columns, sheet_rows=body.sheet_rows, characters=body.characters,
                             modes=body.modes, platform=body.platform, quality=body.quality, review=body.review,
                             check=body.check, music_asset_id=body.music_asset_id, music_prompt=body.music_prompt)

    @app.post("/v1/storyboards/suggest", tags=["storyboard"])
    async def board_suggest(body: StoryboardSuggestIn):
        """The character, the look, and one shot and one motion line per shot, written by an LLM (Gemma 4 31B, then
        DeepSeek, then Kimi K2.6) from the idea and the reference images. Nothing is drawn: fill a board with them."""
        return await suggest_shots(service, body.idea, body.reference_asset_ids, body.count, body.aspect_ratio, body.models,
                                   body.character)

    @app.get("/v1/storyboards/{board_id}", tags=["storyboard"])
    async def board_get(board_id: str):
        return boards.view(board_id)

    @app.patch("/v1/storyboards/{board_id}", tags=["storyboard"])
    async def board_patch(board_id: str, body: StoryboardPatch):
        return boards.update(board_id, **body.model_dump(exclude_none=True))

    @app.delete("/v1/storyboards/{board_id}", tags=["storyboard"])
    async def board_delete(board_id: str):
        return boards.delete(board_id)

    @app.post("/v1/storyboards/{board_id}/shots", tags=["storyboard"])
    async def board_shot_insert(board_id: str, body: StoryboardShotIn):
        """Insert a shot; every other shot keeps its own panel, mode, lines and check."""
        return boards.insert_shot(board_id, body.at, body.shot, body.motion, body.lines, body.mode)

    @app.delete("/v1/storyboards/{board_id}/shots/{number}", tags=["storyboard"])
    async def board_shot_delete(board_id: str, number: int):
        """Remove shot `number` (from 1) with its panel; the others keep theirs."""
        return boards.delete_shot(board_id, number - 1)

    @app.post("/v1/storyboards/{board_id}/shots/{number}/move", tags=["storyboard"])
    async def board_shot_move(board_id: str, number: int, to: int):
        """Move shot `number` to position `to` (both from 1), with its panel, mode, lines and check."""
        return boards.move_shot(board_id, number - 1, to - 1)

    @app.post("/v1/storyboards/{board_id}/draw", tags=["storyboard"], status_code=202)
    async def board_draw(board_id: str, missing_only: bool = False):
        """Draw the board again (every shot), or only the shots that have no panel."""
        return boards.start_draw(board_id, only_missing=missing_only)

    @app.post("/v1/storyboards/{board_id}/panels/{number}", tags=["storyboard"])
    async def board_panel(board_id: str, number: int, body: StoryboardPanelIn):
        """Shot `number` (from 1) drawn again on its own ($0.018), or set to an image from Media."""
        if body.asset_id:
            return boards.set_panel(board_id, number, body.asset_id)
        return await boards.redo_panel(board_id, number, shot=body.shot, keep_setting=body.keep_setting)

    @app.post("/v1/storyboards/{board_id}/approve", tags=["storyboard"], status_code=202)
    async def board_approve(board_id: str, body: StoryboardApproveIn):
        """The panels are good: make the film (what the request asked for, unless overridden here)."""
        return boards.approve(board_id, body.settings, body.segment_seconds, body.mood)

    @app.post("/v1/films", tags=["storyboard"], status_code=202)
    async def films_make(body: FilmIn):
        """Who, what, where it goes: the shots are written (from the idea), drawn or taken from your images or a
        sheet, checked, and filmed -- after your approval (review ask, the default) or straight away (auto)."""
        return await make_film(boards, settings=body.settings, **body.model_dump(exclude={"settings"}))

    @app.get("/v1/poses", tags=["poses"])
    async def poses_list(q: str = ""):
        """The sex-position guide for Studio's pose picker: every position (or those `q` matches) with its tags,
        group and pose-test badge. The same guide the planner and the agent's pose_guide tool read."""
        return pose_guide.index(q)

    @app.get("/v1/poses/{key}", tags=["poses"])
    async def poses_get(key: str):
        found = pose_guide.entry(key)
        if found is None:
            raise NotFound(f"No position {key!r} in the pose guide.")
        return found

    @app.get("/v1/characters", tags=["characters"])
    async def characters_list():
        return {"characters": characters.list()}

    @app.post("/v1/characters", tags=["characters"], status_code=201)
    async def characters_create(body: CharacterIn):
        return characters.create(body.name, body.facts, body.identity_asset_ids, body.notes, body.platform)

    @app.get("/v1/characters/{name}", tags=["characters"])
    async def characters_get(name: str):
        return characters.view(name)

    @app.patch("/v1/characters/{name}", tags=["characters"])
    async def characters_patch(name: str, body: CharacterPatch):
        return characters.update(name, **body.model_dump(exclude_none=True))

    @app.delete("/v1/characters/{name}", tags=["characters"])
    async def characters_delete(name: str):
        return characters.delete(name)

    @app.post("/v1/characters/{name}/pack", tags=["characters"])
    async def characters_pack(name: str, body: CharacterPackIn):
        """Front, back, side and face views drawn as one $0.018 sheet and kept on the character."""
        return await characters.make_pack(name, anatomy=body.anatomy, style=body.style)

    @app.post("/v1/storyboards/{board_id}/render", tags=["storyboard"], status_code=202)
    async def board_render(board_id: str, body: StoryboardRenderIn):
        """Render the film: each shot opens on its panel, in parts of up to nine pictures, joined into one video."""
        return boards.start_render(board_id, body.settings, body.segment_seconds, body.mood, body.music)

    @app.post("/v1/sheets/compose", tags=["storyboard"], status_code=201)
    async def sheets_compose(body: ComposeSheetIn):
        """Existing images merged into one sheet image -- no model call, $0."""
        return await compose_sheet(service, body.asset_ids, body.columns, body.cell_aspect, body.fit, body.border,
                                   body.background, body.title)

    @app.post("/v1/identity-packs", tags=["storyboard"], status_code=201)
    async def make_identity_pack(body: IdentityPackIn):
        """A character's reference views (front, back, side, face; nude views only with anatomy) as one $0.018 sheet."""
        return await identity_pack(service, body.name, body.description, body.identity_asset_ids, body.style, body.anatomy)

    @app.get("/v1/assets/{asset_id}/file", tags=["assets"])
    async def asset_file(asset_id: str, w: int = 0):
        """The asset itself (byte ranges when stored locally), or a JPEG thumbnail at most ``w`` pixels wide."""
        asset = service.store.get_asset(asset_id)
        local = service.local_asset_path(asset) if asset and w <= 0 else None
        if local:
            import mimetypes

            return FileResponse(local, media_type=mimetypes.guess_type(asset["filename"])[0] or "application/octet-stream",
                                filename=asset["filename"], content_disposition_type="inline", headers=CACHE)
        content, media_type = await service.asset_file(asset_id, w)
        return Response(content, media_type=media_type, headers={"cache-control": "private, max-age=86400"})

    @app.post("/v1/images", tags=["assets"], status_code=201)
    async def generate_images(body: ImageRequest):
        return await service.generate_images(body.prompt, model=body.model, reference_asset_ids=body.reference_asset_ids,
                                             size=body.size, n=body.n, seed=body.seed, engine=body.engine,
                                             negative=body.negative, cfg=body.cfg,
                                             loras=[l.model_dump() for l in body.loras], steps=body.steps,
                                             max_adult_loras=body.max_adult_loras, ref_boost=body.ref_boost)

    @app.get("/v1/debug/comfy-logs", tags=["system"])
    async def comfy_logs(lines: int = 200, grep: str = ""):
        """The tail of ComfyUI's log (optionally only lines containing `grep`), to diagnose node errors."""
        try:
            text = await service.comfy.logs()
        except ComfyError as exc:
            raise Unavailable(str(exc)) from exc
        rows = text.splitlines()
        if grep:
            rows = [row for row in rows if grep.lower() in row.lower()]
        return {"lines": rows[-max(1, min(2000, lines)):]}

    @app.get("/v1/images/options", tags=["assets"])
    async def image_options():
        """Image engines: local Krea 2 (installed? busy?) with its LoRA catalogue, and the Atlas models."""
        return await service.image_options()

    @app.get("/v1/images/engines", tags=["assets"])
    async def image_engines_settings():
        """Which image engines are tried, in what order, and what a busy GPU means."""
        return service.image_engines.view()

    @app.put("/v1/images/engines", tags=["assets"])
    async def image_engines_update(body: ImageEngineSettings):
        try:
            return service.image_engines.save(
                generate=None if body.generate is None else [r.model_dump() for r in body.generate],
                edit=None if body.edit is None else [r.model_dump() for r in body.edit],
                busy_mode=body.busy_mode, busy_max_wait_seconds=body.busy_max_wait_seconds,
                confirm_paid=body.confirm_paid, pick_takes=body.pick_takes, qwen21_pe=body.qwen21_pe,
                ph3_upsampler=body.ph3_upsampler, ph3_base=body.ph3_base,
                defaults=None if body.defaults is None else {f: [r.model_dump() for r in rows] for f, rows in body.defaults.items()})
        except SettingsError as exc:
            raise RequestError(str(exc)) from None

    @app.get("/v1/models/defaults", tags=["renders"])
    async def render_model_defaults():
        """The H3 files every render loads, what else is on the pod, and anything configured but missing."""
        options = await service.options()
        return {"models": options["defaults"]["models"],
                "chosen": service.render_models.stored(),
                "available": {"diffusion_models": options["diffusion_models"], "text_encoders": options["text_encoders"],
                              "vae": await service.available_models("vae", refresh=True)},
                "missing": await service.missing_render_models()}

    @app.put("/v1/models/defaults", tags=["renders"])
    async def render_model_defaults_update(body: RenderModelSettings):
        values = {k: v for k, v in body.model_dump().items() if v is not None}
        folders = {"unet_name": "diffusion_models", "clip_name": "text_encoders", "video_vae": "vae", "audio_vae": "vae"}
        for key, name in values.items():
            if not name.strip():
                continue  # "" clears it back to the environment's choice
            files = await service.available_models(folders[key], refresh=True)
            if not any(f == name or f.rsplit("/", 1)[-1] == name for f in files):
                raise RequestError(f"{name!r} is not in ComfyUI's {folders[key]} folder on this pod.")
            # In the folder is not the same as loadable: the image engines keep their own encoders beside
            # the video one, and a render given a narrower model fails inside the first matmul rather than
            # at the loader. Refuse it here, where the name is still in hand to say so.
            if folders[key] in MODEL_FAMILIES and name not in model_family(folders[key], [name]):
                choices = ", ".join(model_family(folders[key], files)) or "none found"
                raise RequestError(f"{name!r} is not a MiniMax H3 {MODEL_FAMILIES[folders[key]][1].lower()}; "
                                   f"it belongs to one of the image engines. Choices: {choices}.")
        try:
            service.render_models.save(values)
        except ValueError as exc:
            raise RequestError(str(exc)) from None
        return await render_model_defaults()

    @app.get("/v1/settings/llm", tags=["system"])
    async def get_llm_settings():
        """The provider and any model overrides, plus whether each key is set and a few of its characters.

        The keys themselves are never returned. Masking them and returning them anyway is what let a panel
        paint the mask into its own input and send it back as the key: the mask of a long key ends in that
        key's last characters, so a guard looking for a trailing "****" did not recognise it, and the real
        key was overwritten by its own disguise on the next save.
        """
        store = service.llm_settings
        stored = {key: value for key, value in store.stored().items() if key not in store.SECRETS}
        set_flags = {f"{key}_set": bool(store.stored().get(key)) for key in store.SECRETS}
        # What each role will actually send on the provider in force. A model id belongs to a provider, so
        # switching one silently re-points every role; without this the first sign of a bad switch is a render
        # failing much later. "honoured" false means this provider does not serve what was asked for.
        return {**stored, **set_flags, **store.hints(), "models": await service.model_report()}

    @app.get("/v1/billing/{provider}", tags=["system"])
    async def billing_report(provider: str, days: int = 30, refresh: bool = False):
        """Balance and spend for one paid service: atlas, openrouter or google (Nano Banana).

        Atlas and OpenRouter are read from their billing APIs; Google has none, so its figures are this
        server's own record of the Nano Banana images it made. days is 1-180 (OpenRouter's per-model data
        stops at 30). Cached for two minutes; refresh=true asks the provider again."""
        return await service.billing(provider.lower(), days=max(1, min(days, 180)), refresh=refresh)

    @app.get("/v1/billing/{provider}/logs", tags=["system"])
    async def billing_logs(provider: str, limit: int = 100, failed: bool = False, before: int | None = None):
        """Every chat call this server made to one service (openrouter or atlas), newest first: what it was
        for, the model and provider that served it, tokens (reasoning included), cost, latency, and how it
        ended -- ok, empty, truncated, error or network. OpenRouter has no API that lists past requests, so
        this is the server's own record; it keeps the last 5000. failed=true shows only the calls that did
        not succeed. Pass next_before as before for the next page."""
        provider = provider.lower()
        if provider not in ("openrouter", "atlas"):
            raise RequestError("Call logs exist for openrouter and atlas.")
        return service.llm_calls(provider, limit=limit, failed_only=failed, before=before)

    @app.get("/v1/billing/openrouter/generations/{generation_id}", tags=["system"])
    async def openrouter_generation(generation_id: str):
        """OpenRouter's own record of one logged call (GET /api/v1/generation): provider, latency, cost."""
        return await service.openrouter_generation(generation_id)

    @app.put("/v1/settings/llm", tags=["system"])
    async def update_llm_settings(body: LLMSettingsUpdate):
        values = body.model_dump(exclude_unset=True)
        try:
            service.llm_settings.save(values)
        except ValueError as exc:
            raise RequestError(str(exc)) from None
        service.forget_llm_clients()
        return await get_llm_settings()

    @app.get("/v1/loras/defaults", tags=["renders"])
    async def video_lora_defaults():
        """The MiniMax H3 LoRAs every render starts with, and whether each one is on this pod."""
        config = load_config(settings.loras_path)
        return {"defaults": default_status(config, await service.available_loras(refresh=True))}

    @app.put("/v1/loras/defaults", tags=["renders"])
    async def video_lora_defaults_update(body: VideoLoraDefaults):
        try:
            save_defaults(settings.loras_path, [r.model_dump() for r in body.defaults])
        except LoraError as exc:
            raise RequestError(str(exc)) from None
        config = load_config(settings.loras_path)
        return {"defaults": default_status(config, await service.available_loras(refresh=True))}

    @app.get("/studio", include_in_schema=False)
    async def studio_page():
        with open(STUDIO_PAGE, "r", encoding="utf-8") as handle:
            return HTMLResponse(handle.read(), headers={"cache-control": "no-store"})

    @app.get("/upload", include_in_schema=False)
    async def upload_page():
        with open(UPLOAD_PAGE, "r", encoding="utf-8") as handle:
            return HTMLResponse(handle.read())

    @app.post("/upload", include_in_schema=False, status_code=201)
    async def upload_page_post(files: list[UploadFile] = File(...)):
        return await _store_uploads(files)

    # ------------------------------------------------------------- jobs

    @app.post("/v1/plans", tags=["jobs"], status_code=202)
    async def create_plan(body: PlanRequest):
        return service.job_view(await service.create_plan(body))

    @app.post("/v1/videos", tags=["jobs"], status_code=202)
    async def create_video(body: VideoRequest):
        return service.job_view(await service.create_video(body))

    @app.post("/v1/videos/replace", tags=["jobs"], status_code=202)
    async def replace_person(body: ReplaceRequest):
        """Replace one person in a video with a character whose face this server generated. The video is cut into
        pieces, each re-rendered as an H3 video edit, joined, and given its original soundtrack back. Poll the job;
        when done, video_url is the finished video (also in the Library, collection Replaced)."""
        return service.job_view(await replacer.start(
            video_asset_id=body.video_asset_id, source_job_id=body.source_job_id, who=body.who, character=body.character,
            picture_asset_ids=body.picture_asset_ids, direction=body.direction, settings=body.settings))

    @app.get("/v1/jobs", tags=["jobs"])
    async def list_jobs(limit: int = 50, view: str = "full", since: float | None = None):
        """view=summary drops scripts, prompts and segment links; since returns only jobs changed after that time."""
        now = time.time()
        jobs = service.list_jobs(min(limit, 500))
        if since is not None:
            jobs = [job for job in jobs if job["updated_at"] > since]
        render = service.job_summary if view == "summary" else service.job_view
        return {"jobs": [render(job) for job in jobs], "server_time": now}

    @app.get("/v1/jobs/{job_id}", tags=["jobs"])
    async def get_job(job_id: str):
        return service.job_view(service.get_job(job_id))

    @app.post("/v1/jobs/{job_id}/cancel", tags=["jobs"])
    async def cancel_job(job_id: str):
        return service.job_view(await service.cancel(job_id))

    @app.post("/v1/jobs/{job_id}/retry", tags=["jobs"], status_code=202)
    async def retry_job(job_id: str):
        return service.job_view(await service.retry(job_id))

    async def _media(request: Request, location: tuple[str, str, str], name: str, download: bool):
        """Serve a video: from disk with byte ranges when ComfyUI's output folder is local,
        otherwise proxied from ComfyUI with the Range header forwarded."""
        disposition = "attachment" if download else "inline"
        local = service.local_output(*location)
        if local:
            return FileResponse(local, media_type="video/mp4", filename=name, content_disposition_type=disposition, headers=CACHE)
        opened = await service.open_remote(*location, request.headers.get("range"))
        headers = {**opened["headers"], **CACHE, "content-disposition": f'{disposition}; filename="{name}"'}
        return StreamingResponse(opened["body"], status_code=opened["status"], headers=headers,
                                 media_type=headers.get("content-type", "video/mp4"))

    @app.get("/v1/jobs/{job_id}/video", tags=["downloads"])
    async def download_video(request: Request, job_id: str, download: int = 0):
        return await _media(request, service.video_location(job_id), f"hawk_h3_{job_id[:8]}.mp4", bool(download))

    @app.get("/v1/jobs/{job_id}/segments/{number}", tags=["downloads"])
    async def download_segment(request: Request, job_id: str, number: int, download: int = 0):
        return await _media(request, service.segment_location(job_id, number), f"hawk_h3_{job_id[:8]}_segment_{number:03d}.mp4", bool(download))

    @app.get("/v1/jobs/{job_id}/thumb", tags=["downloads"])
    async def job_thumb(job_id: str, w: int = 640):
        return Response(await service.job_thumb(job_id, w), media_type="image/jpeg", headers=CACHE)

    @app.post("/v1/jobs/{job_id}/drive", tags=["downloads"], status_code=202)
    async def export_to_drive(job_id: str):
        service.video_location(job_id)
        exporter.schedule(job_id, force=True)
        return service.job_view(service.get_job(job_id))

    @app.get("/v1/drive/export", tags=["downloads"])
    async def drive_export_settings():
        return {**exporter.settings(), **snapshots.state()}

    @app.post("/v1/drive/snapshot", tags=["downloads"])
    async def drive_snapshot_now():
        """Copy the chats and jobs to Drive right now, without waiting for the next scheduled one."""
        if not drive.available:
            raise RequestError("Google Drive is not mounted on the server. "
                               "Run drive.mount('/content/drive') in the notebook.")
        await snapshots.snapshot(force=True)
        return snapshots.state()

    @app.post("/v1/drive/back-up-uploads", tags=["downloads"])
    async def drive_back_up_uploads():
        """Copy every uploaded image that has no Drive copy yet into the Drive image folder. New uploads are
        copied as they arrive; this is for the ones from before. Lists any whose file is already gone."""
        return await service.back_up_existing_uploads()

    @app.put("/v1/drive/export", tags=["downloads"])
    async def drive_export_update(body: DriveExportSettings):
        return exporter.save_settings(enabled=body.enabled, folder=body.folder, segments=body.segments,
                                     images=body.images, image_folder=body.image_folder, uploads=body.uploads,
                                     snapshots=body.snapshots, snapshot_folder=body.snapshot_folder,
                                     snapshot_minutes=body.snapshot_minutes)

    # ------------------------------------------------------------ prompts

    def _prompt_name(name: str) -> str:
        if name not in PROMPT_NAMES:
            raise NotFound(f"No prompt {name!r}; use one of {', '.join(PROMPT_NAMES)}.")
        return name

    @app.get("/v1/prompts", tags=["prompts"])
    async def prompts_list():
        return {"prompts": [service.prompts.view(name) for name in PROMPT_NAMES]}

    @app.get("/v1/prompts/{name}", tags=["prompts"])
    async def prompt_get(name: str):
        return service.prompts.view(_prompt_name(name))

    @app.put("/v1/prompts/{name}", tags=["prompts"])
    async def prompt_save(name: str, body: PromptIn):
        return service.prompts.save(_prompt_name(name), body.text)

    @app.post("/v1/prompts/{name}/reset", tags=["prompts"])
    async def prompt_reset(name: str):
        return service.prompts.save(_prompt_name(name), None)

    # ------------------------------------------------------------ agent

    @app.get("/v1/agent/models", tags=["agent"])
    async def agent_models():
        try:
            models = await service.atlas.list_models()
        except Exception as exc:  # AtlasError or network
            raise Unavailable(str(exc)) from None
        # The effective defaults, not the pod's own: an agent or planner model set in the LLM panel is what
        # a new chat actually opens on, so the dropdown has to mark that one rather than the one it replaced.
        llm = service.llm()
        return {"models": models,
                # Resolved against this provider's own catalogue, so the dropdown marks a model it lists. The
                # chains are returned beside them because that is what the settings fields hold.
                "default_agent_model": await service.model_for("director", models),
                "default_prose_model": await service.model_for("prose", models),
                "default_planner_model": await service.model_for("planner", models),
                "model_chains": {role: card["configured"] for role, card in (await service.model_report(models)).items()},
                "provider": llm.llm_provider,
                "configured": service.atlas.configured}

    @app.post("/v1/agent/sessions", tags=["agent"], status_code=201)
    async def agent_create(body: AgentSessionIn):
        session = agent.create_session(body.title, body.persona, body.model, body.prose_model)
        if any(v is not None for v in (body.name, body.avatar_asset_id, body.cast, body.adaptive, body.whispers)):
            session = agent.update_session(session["id"], name=body.name, avatar_asset_id=body.avatar_asset_id,
                                           cast=[m.model_dump() for m in body.cast] if body.cast is not None else None,
                                           adaptive=body.adaptive, whispers=body.whispers)
        return agent.public(session)

    @app.get("/v1/agent/sessions", tags=["agent"])
    async def agent_list():
        return {"sessions": [agent.public(session) for session in agent.list_sessions()]}

    @app.get("/v1/agent/sessions/{session_id}", tags=["agent"])
    async def agent_get(session_id: str, after: int = 0, before: int = 0, limit: int = 0):
        """The chat. after=<id> polls for what is new; limit=<n> opens on the last n messages and
        before=<id> pages backwards from there, so a long chat does not have to be built all at once."""
        return agent.view(session_id, after, before, max(0, min(500, limit)))

    @app.patch("/v1/agent/sessions/{session_id}", tags=["agent"])
    async def agent_update(session_id: str, body: AgentSessionIn):
        return agent.public(agent.update_session(session_id, title=body.title, persona=body.persona, model=body.model,
                                                 prose_model=body.prose_model,
                                                 name=body.name, avatar_asset_id=body.avatar_asset_id,
                                                 cast=[m.model_dump() for m in body.cast] if body.cast is not None else None,
                                                 adaptive=body.adaptive, whispers=body.whispers,
                                                 hidden_mode=body.hidden_mode))

    @app.post("/v1/agent/sessions/{session_id}/hidden-shots", tags=["agent"], status_code=201)
    async def agent_hidden_shot(session_id: str, body: HiddenShotIn):
        """An image or video of an agent-created character that no character in the chat ever learns about."""
        return await agent.hidden_shot(session_id, body.description, members=body.members, kind=body.kind)

    @app.post("/v1/agent/sessions/{session_id}/hidden-messages", tags=["agent"], status_code=202)
    async def agent_hidden_message(session_id: str, body: HiddenMessageIn):
        """A private instruction to the background agent, which plans and makes the shots."""
        return agent.hidden_message(session_id, body.text, members=body.members)

    @app.get("/v1/agent/sessions/{session_id}/hidden-shots", tags=["agent"])
    async def agent_hidden_shots(session_id: str):
        return agent.hidden_shots(session_id)

    @app.get("/v1/agent/sessions/{session_id}/memory", tags=["agent"])
    async def agent_memory(session_id: str):
        """Long-term memory: each character's canon (rules, lasting changes, facts) and identity pictures, and the
        chat's story so far. Captured automatically every turn and shown to every model that answers."""
        return agent.memory_view(session_id)

    @app.put("/v1/agent/sessions/{session_id}/memory", tags=["agent"])
    async def agent_memory_update(session_id: str, body: AgentMemoryIn):
        """Edit the long-term memory by hand: add rules, replace a character's canon or identity pictures, or the story."""
        return agent.set_memory(session_id, member=body.member, canon=body.canon, refs=body.refs, story=body.story,
                                add=body.add, past=body.past)

    @app.get("/v1/agent/sessions/{session_id}/graph", tags=["agent"])
    async def agent_graph(session_id: str):
        """The entities and relations this chat has accumulated, newest first.

        A cheap summary model will occasionally invent one, so this exists to be read: a wrong fact can be
        deleted below, and HAWK_AGENT_GRAPH_RECALL=0 turns injection off entirely while still collecting.
        """
        return agent.graph_view(session_id)

    @app.delete("/v1/agent/sessions/{session_id}/graph/facts/{fact_id}", tags=["agent"])
    async def agent_forget_fact(session_id: str, fact_id: int):
        return agent.forget_fact(session_id, fact_id)

    @app.post("/v1/agent/sessions/{session_id}/messages", tags=["agent"], status_code=202)
    async def agent_send(session_id: str, body: AgentMessageIn):
        sent = await agent.send(session_id, body.text, body.attachments, narration=body.narration)
        return {**sent, "session": agent.public(sent["session"])}

    @app.post("/v1/agent/sessions/{session_id}/talk", tags=["agent"], status_code=202)
    async def agent_talk(session_id: str, body: AgentTalkIn):
        """Group chats: let the characters talk to each other for a few rounds (stop any time)."""
        return agent.public(agent.talk(session_id, body.rounds, body.makes))

    @app.post("/v1/agent/sessions/{session_id}/compact", tags=["agent"])
    async def agent_compact(session_id: str):
        """Summarise all but the last few messages now, so each model call sends less. The full history is kept."""
        result = await agent.compact(session_id)
        return {**result, "session": agent.public(result["session"])}

    @app.post("/v1/agent/sessions/{session_id}/stop", tags=["agent"])
    async def agent_stop(session_id: str):
        return agent.public(agent.request_stop(session_id))

    @app.delete("/v1/agent/sessions/{session_id}/messages/{message_id}", tags=["agent"])
    async def agent_forget(session_id: str, message_id: int, mode: str = "hide"):
        """Take a message out of what the models see: mode "hide" keeps a greyed-out bubble you can restore,
        "purge" removes it for good. An assistant reply takes its tool results with it."""
        result = agent.forget_message(session_id, message_id, mode)
        return {**result, "session": agent.public(result["session"])}

    @app.post("/v1/agent/sessions/{session_id}/messages/{message_id}/restore", tags=["agent"])
    async def agent_restore(session_id: str, message_id: int):
        """Put a hidden message back into the conversation the models see."""
        result = agent.restore_message(session_id, message_id)
        return {**result, "session": agent.public(result["session"])}

    @app.post("/v1/agent/sessions/{session_id}/forget_last", tags=["agent"])
    async def agent_forget_last(session_id: str):
        """Hide the newest reply and the tool results that came with it."""
        result = agent.forget_last(session_id)
        return {**result, "session": agent.public(result["session"])}

    @app.post("/v1/agent/sessions/{session_id}/memory/tidy", tags=["agent"])
    async def agent_memory_tidy(session_id: str):
        """Move finished tasks out of permanent memory into the story and merge items that say the same thing."""
        return agent.tidy_memory(session_id)

    @app.post("/v1/agent/sessions/{session_id}/regenerate", tags=["agent"])
    async def agent_regenerate(session_id: str):
        """Answer the last message again: the newest reply is hidden (restorable) and a new run starts."""
        result = agent.regenerate(session_id)
        return {**result, "session": agent.public(result["session"])}

    @app.get("/v1/people", tags=["agent"])
    async def people():
        """Everyone in any chat or the character library, grouped by name: their chats, memory sizes, album count."""
        return {"people": await asyncio.to_thread(agent.people)}

    @app.post("/v1/agent/sessions/{session_id}/bring_in", tags=["agent"])
    async def agent_bring_in(session_id: str, body: dict):
        """Add a character from another chat with their persona, look, canon and growth."""
        from_session, member = str(body.get("from_session") or ""), str(body.get("member") or "")
        if not from_session or not member:
            raise RequestError("Give from_session and member.")
        return agent.public(agent.bring_in(session_id, from_session, member, full=bool(body.get("full"))))

    @app.post("/v1/agent/sessions/{session_id}/listeners", tags=["agent"], status_code=201)
    async def agent_listener_add(session_id: str, body: dict):
        """Someone listens to this chat in secret: never in a turn, a prompt or a picture, and nobody knows. Give
        name and persona, or draft=true to write the persona from what the chat says about them."""
        return await agent.add_listener(session_id, str(body.get("name") or ""), str(body.get("persona") or ""),
                                        str(body.get("avatar_asset_id") or ""), draft=bool(body.get("draft")))

    @app.post("/v1/agent/sessions/{session_id}/listeners/draft", tags=["agent"])
    async def agent_listener_draft(session_id: str, body: dict):
        """A persona for someone this chat talks about, from what it says about them, to edit before adding."""
        return {"persona": await agent.draft_listener(session_id, str(body.get("name") or ""))}

    @app.delete("/v1/agent/sessions/{session_id}/listeners/{name}", tags=["agent"])
    async def agent_listener_remove(session_id: str, name: str):
        return agent.remove_listener(session_id, name)

    @app.get("/v1/agent/sessions/{session_id}/listeners/{name}/context", tags=["agent"])
    async def agent_listener_context(session_id: str, name: str):
        """What the listener already knew before listening: saved text, or a draft of the story so far."""
        return agent.listener_context(session_id, name)

    @app.put("/v1/agent/sessions/{session_id}/listeners/{name}/context", tags=["agent"])
    async def agent_listener_context_set(session_id: str, name: str, body: dict):
        return agent.set_listener_context(session_id, name, str(body.get("context") or ""))

    @app.get("/v1/agent/sessions/{session_id}/listeners/{name}/heard", tags=["agent"])
    async def agent_listener_heard(session_id: str, name: str):
        """What the listener has heard so far, as they would remember it: the scene, the events and the words."""
        return await agent.listener_heard(session_id, name)

    @app.post("/v1/agent/sessions/{session_id}/listeners/{name}/alone", tags=["agent"])
    async def agent_listener_alone(session_id: str, name: str):
        """A one-on-one chat with the listener, who remembers everything they overheard (the same chat each time)."""
        return await agent.listener_alone(session_id, name)

    @app.post("/v1/agent/sessions/{session_id}/listeners/{name}/join", tags=["agent"])
    async def agent_listener_join(session_id: str, name: str, body: dict | None = None):
        """The listener joins the cast, with their one-on-one chat and what they overheard; announce=true adds
        "<name> walks in." to the chat."""
        return await agent.listener_join(session_id, name, announce=bool((body or {}).get("announce")))

    @app.post("/v1/agent/sessions/{session_id}/cast/{name}/listen", tags=["agent"])
    async def agent_back_to_listening(session_id: str, name: str):
        """A character who joined from listening goes back to listening in secret, keeping what they heard."""
        return agent.back_to_listening(session_id, name)

    @app.delete("/v1/agent/sessions/{session_id}", tags=["agent"])
    async def agent_delete(session_id: str):
        await agent.delete_session(session_id)
        return {"deleted": session_id}

    app.mount("/", mcp_app)  # serves /mcp; mounted last so the routes above win
    app.add_middleware(GZipMiddleware, minimum_size=1024, exclude_content_types=NO_GZIP)
    app.add_middleware(AuthMiddleware, token=settings.token)
    return app
