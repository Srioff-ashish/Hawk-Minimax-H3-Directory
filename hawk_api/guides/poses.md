# Sex-position guide

For explicit scenes between consenting adults. Both people are always adults; the server refuses anything else.

## Rules for every position

- Write the geometry and the tags. The base models know no position names: write where each body is, what carries its weight, where every limb goes, where the bodies touch and which way each faces. The adult LoRAs, though, were trained on captions full of position and act tags (missionary, cowgirl, doggystyle, pov, vaginal sex), so end every explicit prompt with a short tag line: the entry's tags, the act ("vaginal sex, vaginal penetration" or "anal sex, anal penetration"), and "pov" for a POV shot. Tested on the pod: a prompt ending in "missionary, vaginal sex, vaginal penetration, pov" drew the position cleanly where geometry alone did not.
- Name penetration plainly: vaginal or anal, and the direction he enters from (from behind, from above, from below). Every entry below works for both unless it says otherwise; for anal, say so in the same sentence as the position, not in a later one.
- Two complete, separate bodies. Give each body its own sentences and account for all four of its limbs ("her left leg ... her right leg ..."). Otherwise the engines merge the bodies, drop a leg or add a spare arm. Say whose hand is where: "his right hand", never just "a hand".
- Weight and support: say what holds each body up (the bed under her back, his knees, his arms, the wall). A body with nothing named under it floats or slides.
- Faces: say where each face points and what it shows (eyes closed, mouth open, looking back over her shoulder, looking down at her). In rear-entry and standing positions her face is easily lost; turn it toward the camera or a mirror if it matters.
- The camera must see the contact. Measured on the pod (same seed, cowgirl): an exact side profile hid it behind her near thigh, a low angle from the foot of the bed showed it, and a first-person POV showed it too. When a thigh, hip or his back would be between the camera and the point where they join, move the camera rather than hope.
- POV (from his eyes, looking down along his own body) leaves only one body to draw. Say so outright: "the man is out of frame", with only his hands, forearms or penis in the foreground. Never write "two complete bodies" or describe his whole body in a POV prompt: that pulls the second body back in, and Qwen Image 2.1 merges or breaks it. POV is the most reliable framing for explicit images on Qwen 2.1 and a strong one on Krea 2. Use a portrait frame (e.g. 1024x1536) for POV.
- Kneeling: write "her knees on the bed on either side of his waist, her shins flat on the bed behind her", not just "kneels astride". Krea 2 follows it. Qwen Image 2.1 does not (tested, same seed, front and POV): it draws her squatting with her knees up whatever the wording, so when a kneeling position matters in a still, use Krea 2.
- Pick the camera angle the entry tells you to. Side profile shows the contact in the lying positions. A three-quarter rear view works for rear entry, and a low angle from the foot of the bed works for her on top. A camera on the wrong side hides the pose and the model guesses. Say the framing too: full figure for standing positions, hip-to-head for lying ones.
- Video: one position per segment. Changing position inside a segment breaks the bodies; a change of position is a new segment. Describe the motion that position makes (whose hips move, the rhythm, what sways or grips) and keep it possible: the body that carries the weight cannot also be the one swinging freely. Name the speed (slow, steady, fast) and keep it the same for the whole segment unless the change is the point.
- Images: one frozen moment. Drop the motion line and keep the rest. What works for explicit stills (tested on Qwen 2.1 with its NSFW LoRA): open with the kind of photo ("amateur candid phone photo", "POV porn still"), then spend most of the words on her: face and expression (eyes, brows, mouth, where she looks), skin, hair, body, jewellery; then the position's geometry and what the camera sees at the frame edges ("her spread knees at the bottom corners of the frame"); then the background and light in a sentence or two; then the camera ("high angle, medium shot"); then the tag line. Plain explicit words read better than clinical ones. For Qwen 2.1 outside POV, keep its long paragraph and say "two complete, separate adult bodies" with which parts of each are visible -- but expect merged bodies; prefer POV or Krea 2 for two full bodies.
- Sound (video): the slap, breath and moans follow the rhythm you wrote; script them in the soundscape like any other sound, with the exclusion sentence.
- With picture references, say which <Picture N> is which person before describing the pose, and keep each person's face, skin and build tied to their own reference. A pose reference (<Pose N>) shows the bodies' positions only; still describe them in words.
- Facing away is the hardest thing to get (tested on Krea 2): chairman, caboose and rider on fire all came back face to face. Say it three ways: "facing away from him", "her back against his chest" (or "her head toward his feet"), and that they both face the same direction, toward the camera. Reversed bodies (69) likewise: say their bodies point in opposite directions, her head at his hips and his head between her thighs. If that still fails, place them in the frame: where the camera stands and where each head is ("his head on the pillow at the left of the frame, hers at the right near his feet"; "seen from the foot of the bed, her face toward the camera, his just behind her shoulder"). Tested: that fixed rider on fire and caboose when the wording alone did not.
- Describe one woman and one position. A prompt that also mentions a variant ("or reverse: she faces his feet") drew two women (tested, cowgirl). Use a portrait frame for her-on-top positions.
- A tag that is also an object gets drawn as the object: tested on Krea 2, "wheelbarrow" in the tag line put a garden wheelbarrow in the room. Keep such names (wheelbarrow, bridge, table, chair) out of the tag line and describe the bodies instead.
- Threesomes (the dp- entries: always exactly one woman and two men, all consenting adults): say "exactly two men and one woman, nobody else in the room" -- tested on Krea 2, doggy DP and amazon DP came back with a third man standing at the side. If it persists (doggy DP did), open with the full head count and where each one is: "exactly three people in the whole picture and no one else: the woman, the dark-haired man lying under her and the blond man crouching behind her; no other man anywhere, nobody standing at the side" -- that fixed it. three bodies merge even more easily than two. Make the two men look different and name them by that look every time ("the dark-haired man", "the blond man") or by place ("the man beneath her", "the man behind her"); never "he" once there are two. Give each body its own sentence and account for every limb. Say which man is in her vagina and which in her anus, in the same sentence as the position. Camera is what makes or breaks DP: from the side, one man always hides the other's contact point and the model guesses it (tested: wrong anatomy, a man not inside her, a stray penis). Put the camera where both contact points are seen at once -- low behind or in front of her at hip height looking between her legs, or overhead -- frame close on the hips (faces beyond them), and open the prompt with the head count ("exactly three people and no one else"), then the camera sentence, then the bodies -- with the camera first and the count later, a third man came back (tested). The camera that works differs by position: stacked ones (one man under her, one behind or above) want a low camera behind her; the others keep the side view their entry gives.
- Frame shape follows the bodies. Lying-down positions need a wide 16:9 video frame: in 9:16 the model sits or kneels two lying bodies upright (tested on beta5: prone-bone, seashell, tabletop, sixty-nine and others failed in 9:16 and came out right at 16:9). Keep 9:16 for standing, upright kneeling, her-on-top and POV. An entry's frame: line says which; set aspect_ratio to match.
- Not every item in a sex manual can be shown. A pelvic-floor squeeze (pompoir) happens inside the body: show its effect on faces and breath, not as a position. A full-body rotation without withdrawing (the classical "acrobatic turn") cannot be shown in one shot either: cut between two positions instead.

## missionary-pillow — Elevated missionary (pillow under her hips)
aliases: elevated missionary, pillow missionary, raised hips missionary
tags: missionary, on back, spread legs, pillow under hips
her: On her back with her head low on the bed and a firm pillow under her hips, so her pelvis is tilted up. Her thighs are spread and her knees bent, feet flat on the bed or lifted off it.
him: Kneeling upright between her thighs, knees on the bed, torso upright or leaning slightly over her.
hands: His hands grip her hips or her thighs; hers hold the sheets above her head or his forearms.
faces: She faces the ceiling, head back, eyes on him or closed; he looks down at her.
camera: Side profile at bed height, hip-to-head framing; or a high angle over his shoulder onto her face.
pov: From his eyes kneeling between her thighs, high angle looking down at her face and body; the man is out of frame except his penis entering her at the bottom; her spread knees at the bottom corners.
motion: Slow deep thrusts from his hips; her raised pelvis rocks with each one and her breasts move up the bed.
watch: The pillow vanishes and her hips drop flat; name the pillow under her hips in every description.
prompt: She lies on her back, head low, a firm pillow raising her hips; her thighs are spread with knees bent and feet on the bed. He kneels upright between her thighs, both hands gripping her hips, penetrating her from above with slow deep thrusts.

## butterfly — Butterfly / V position
aliases: butterfly, v position, legs in a v
tags: missionary, legs up, spread legs, edge of bed
her: On her back with her hips right at the edge of the bed, both legs raised straight and held wide apart in a V.
him: Standing on the floor at the edge of the bed (or kneeling on it), between her legs, hips level with hers.
hands: He holds her ankles or calves, keeping the V open; her hands hold the backs of her thighs or grip the bedcover.
faces: She looks up along her body at him; he looks down at the contact or at her face.
camera: Side profile at waist height, full length of her legs in frame; or straight on from behind his shoulder.
pov: From his eyes standing at the edge of the bed, her raised legs in a V either side of the frame, his hands on her ankles at the top corners.
motion: He controls the depth with his hips while holding her legs apart; her body stays planted, only her legs sway.
watch: Her legs drift together or bend; say "straight and wide apart" and that he is holding them.
prompt: She lies on her back at the edge of the bed, both legs raised straight up and spread wide in a V, her hands holding the backs of her thighs. He stands upright on the floor between her legs, gripping her ankles to keep them apart, penetrating her.

## knees-out — Deep missionary, knees drawn up and out
aliases: deep missionary, knees to the sides, frog legs
tags: missionary, spread legs, knees up, deep penetration
her: On her back, knees bent and drawn up and out toward her ribs, thighs open wide to the sides, feet in the air.
him: Kneeling close between her thighs, leaning forward over her.
hands: His hands are planted on the bed beside her chest, or pushing her knees outward; hers hold her own knees open or his back.
faces: Close together, his face above hers; foreheads nearly touching in the lean.
camera: High three-quarter angle from beside her head, showing her folded legs and his torso; or side profile.
pov: From his eyes leaning over her, her face close below, her bent knees at the frame's sides.
motion: Short deep thrusts; her knees bounce at her sides.
watch: Her knees collapse inward onto his chest; say "out to the sides".
prompt: She lies on her back with her knees bent and pulled up and out toward her ribs, thighs spread flat to the sides and feet in the air, her hands holding her knees open. He kneels close between them, leaning over her with his hands on the bed beside her chest, penetrating her deeply.

## closed-leg — Closed-leg missionary
aliases: closed leg missionary, legs together missionary
tags: missionary, legs together, lying on top
her: On her back, legs straight and pressed together, toes pointed.
him: Lying on top of her, his legs straight and outside hers, his weight on his forearms.
hands: His forearms are on the bed either side of her head; her hands are on his back or buttocks.
faces: Face to face, close; kissing or his mouth at her neck.
camera: Side profile at mattress level, showing both pairs of straight legs.
pov: From his eyes just above her face; mostly her face and shoulders, his forearms at the frame's sides.
motion: Small grinding thrusts; her thighs stay squeezed together.
watch: Her legs part on their own; say "pressed together" and that his legs are outside hers.
prompt: She lies on her back with her legs straight and pressed together. He lies on top of her, his legs straight on either side of hers, propped on his forearms beside her head, penetrating her between her closed thighs with small grinding thrusts.

## flatiron — Flatiron (face down, thighs closed)
aliases: flatiron, tight leg prone
tags: prone bone, lying on stomach, legs together, from behind
her: Lying face down, a pillow under her hips so her buttocks are raised, legs straight and thighs squeezed together.
him: On top of her from behind, his legs straight outside hers.
hands: His hands are planted beside her shoulders or holding her wrists down; her arms are stretched forward gripping the sheets.
faces: Her cheek rests on the bed, face turned toward the camera; his face is near her ear.
camera: Side profile at bed level, or low three-quarter rear.
frame: wide 16:9 (in 9:16 the bodies get stood or sat upright)
pov: From his eyes above her back, looking down along her spine to her raised hips, his hands beside her shoulders.
motion: Pressing thrusts from behind; her raised hips lift slightly into him.
watch: Her face ends up buried and lost; turn her cheek to the camera.
prompt: She lies face down with a pillow under her hips, legs straight and thighs pressed tight together, arms stretched forward gripping the sheets, her cheek on the bed facing the camera. He lies over her from behind, legs straight outside hers and hands planted beside her shoulders, penetrating her from behind.

## leg-wrap — Leg-wrap missionary
aliases: leg wrap, leg lock missionary
tags: missionary, leg lock, lying on top
her: On her back, one thigh crossed over the back of his thigh and locked there, the other leg flat on the bed.
him: Lying on top of her, chest close to hers.
hands: Her arms wrap around his back; his forearms are on the bed beside her.
faces: Face to face, kissing or cheek to cheek.
camera: Side profile on the side of her locked leg.
frame: wide 16:9 (in 9:16 the bodies get stood or sat upright)
pov: From his eyes just above her face, her arms around his neck, her wrapped leg out of frame. Mostly a face shot.
motion: She pulls him in with the locked leg; close, slow grinding.
watch: The wrapped leg is drawn as a third leg of his; say whose leg is over whose.
prompt: She lies on her back; her right leg wraps over the back of his left thigh and locks him against her, her left leg flat on the bed, her arms around his back. He lies on top of her, chest to chest, penetrating her with slow grinding thrusts.

## candle — Legs up / Candle
aliases: candle, legs up, legs straight up
tags: missionary, legs up, legs together
her: On her back, both legs raised straight up together, thighs closed, ankles resting against one of his shoulders.
him: Kneeling upright at her hips.
hands: One of his arms hugs her raised legs to his chest; the other hand holds her hip. Her hands are flat on the bed.
faces: She looks up past her legs at him; he looks down at her.
camera: Side profile, waist height, her whole raised legs in frame.
pov: From his eyes kneeling, her raised legs filling one side of the frame, her face beyond them, his arm around her legs in the foreground.
motion: Upright thrusts while he holds her legs; her feet sway above his shoulder.
watch: Her feet get cropped out of the top of the frame; frame wide enough for her raised feet.
prompt: She lies on her back with both legs raised straight up and pressed together, her ankles against his right shoulder. He kneels upright at her hips, his right arm hugging her legs to his chest and his left hand on her hip, penetrating her.

## anvil — Legs on shoulders / Anvil
aliases: anvil, legs on shoulders, ankles on shoulders
tags: legs over shoulders, missionary, deep penetration
her: On her back, both calves over his shoulders, her hips lifted off the bed.
him: Kneeling and leaning far forward over her, so her legs fold toward her chest.
hands: His hands are planted on the bed beside her ribs; hers grip his forearms or the sheets.
faces: His face is above hers, close; she looks up at him between her raised legs.
camera: Side profile from her hip height.
pov: From his eyes leaning over her, her calves on his shoulders at the top corners, her face below.
motion: Deep downward thrusts; her lifted pelvis takes his weight.
watch: Her legs end up in front of his shoulders instead of on top; say "calves resting on his shoulders".
prompt: She lies on her back with both calves resting on his shoulders and her hips lifted off the bed. He kneels and leans far forward over her, hands planted beside her ribs, penetrating her deeply from above.

## knees-to-chest — Knees to chest / Deep impact
aliases: knees to chest, deep impact
tags: mating press, knees to chest, deep penetration
her: On her back, knees bent and pressed against her own chest, shins vertical, feet in the air.
him: Kneeling at her hips, leaning his weight forward onto her knees.
hands: Both his hands push her knees down against her chest; hers hold his wrists.
faces: She looks up at him over her knees; his face is above her knees.
camera: Side profile.
pov: From his eyes, his hands on her knees in the foreground, her face just beyond them.
motion: Compact deep thrusts; he leans his weight into her knees.
watch: Her knees and his chest blend together; give her knees, his hands and his chest each their own place.
prompt: She lies on her back with her knees bent and pressed to her chest, feet in the air, holding his wrists. He kneels at her hips, both hands pushing her knees down against her chest, penetrating her deeply.

## full-nelson-lying — Lying full nelson
aliases: lying full nelson, full nelson on her back, legs behind head, lying in a full nelson, lying down full nelson, full nelson lying, full nelson lying down, lying down in a full nelson
tags: mating press, legs behind head, folded, deep penetration
her: On her back with her legs folded back past her chest toward her head, her knees beside her ears, her hips raised off the bed.
him: Kneeling (or squatting) over her raised hips, leaning his weight forward and down.
hands: Her own arms hook under her knees and hold them back; his hands press the backs of her thighs.
faces: Her face is framed between her own knees, looking up at him.
camera: Side profile, or above from beside her head.
pov: From his eyes over her raised hips, her folded legs either side of her face, his hands on the backs of her thighs.
motion: He thrusts downward into her raised hips; her body stays folded.
watch: The model straightens her legs; say "knees beside her ears" and that her arms hold them there.
prompt: She lies on her back with her legs folded far back over her chest, knees beside her ears and hips raised, her arms hooked under her knees to hold them. He kneels over her raised hips, hands pressing the backs of her thighs, thrusting down into her.

## full-nelson-standing — Standing full nelson
aliases: standing full nelson, full nelson, lifted full nelson, full nelso
tags: full nelson, standing sex, suspended, spread legs, from behind, feet off ground
her: Lifted off the floor with her back against his chest, facing away from him and toward the camera. Her legs are raised and spread, knees pulled up toward her shoulders, her feet off the floor. Her whole weight hangs in his hold.
him: Standing behind her with his feet planted apart and knees slightly bent, taking her weight.
hands: His arms thread under her knees from behind and his hands lock behind her neck, which pushes her head slightly forward. Her arms are raised and bent over his forearms, hands loose or holding his wrists.
faces: Her face is toward the camera, mouth open; his head is behind hers, over her shoulder.
camera: Facing them from the front, full figure, slightly low; or three-quarter front. Never from behind: his body hides everything.
pov: No real POV: his head is behind hers. Use the front view.
motion: He bounces her up and down on him from below; her spread legs and breasts bounce with each thrust.
watch: Her feet end up on the floor and it becomes standing doggy; say "lifted off the floor" and "her feet off the floor". His arms must go under her knees, not round her waist.
prompt: He stands with his feet planted apart, holding her off the floor with her back against his chest, facing away from him toward the camera. His arms thread under her knees from behind and his hands lock behind her neck, so her legs are lifted and spread with her knees up by her shoulders and her feet off the floor. He penetrates her from below and behind, bouncing her on him.

## half-folded — Half-folded missionary
aliases: half folded, one knee up
tags: missionary, one leg up, knee to chest
her: On her back, one knee drawn to her chest, the other leg straight and flat on the bed.
him: Kneeling between her legs.
hands: One of his hands holds the raised knee against her chest, the other her hip; her hands grip the sheets.
faces: She looks up at him; he looks down at her.
camera: Side profile on the straight-leg side.
pov: From his eyes kneeling, his hand on her raised knee in the foreground, her face beyond.
motion: Angled thrusts; the raised knee rocks.
watch: Both legs come up; name which knee is raised and which leg stays flat.
prompt: She lies on her back, her right knee drawn up to her chest and her left leg straight on the bed. He kneels between her legs, his left hand holding her raised knee and his right on her hip, penetrating her at an angle.

## split-bamboo — Split bamboo / one leg up
aliases: split bamboo, one leg up, one leg on shoulder
tags: missionary, leg on shoulder, one leg up
her: On her back, one leg raised straight onto his shoulder, the other flat on the bed.
him: Kneeling upright, straddling her flat leg.
hands: He hugs the raised leg to his chest; her hands are on the bed or her breasts.
faces: She looks up along the raised leg at him.
camera: Side profile on the raised-leg side.
pov: From his eyes, her raised leg running up the side of the frame past his shoulder, her face below.
motion: Upright thrusts. For variety switch which leg is up between segments, not inside one.
watch: The raised leg ends up behind him; say "resting on his right shoulder, in front of his chest".
prompt: She lies on her back, her left leg raised straight and resting on his right shoulder, her right leg flat on the bed. He kneels upright straddling her flat leg, hugging her raised leg against his chest, penetrating her.

## extreme-one-leg — Extreme one leg up
aliases: heel to forehead, extreme one leg
tags: missionary, leg up, flexible, straight leg
her: On her back, one leg raised perfectly straight with her heel resting against his forehead, the other leg stretched out flat.
him: Kneeling upright.
hands: One of his hands steadies her raised calf; the other holds her hip.
faces: His face is turned up toward her heel; she looks up the line of her leg.
camera: Side profile, full figure.
pov: Awkward from his eyes (her foot is on his forehead). Use the side profile.
motion: Slow and careful; the raised leg stays straight. Needs real flexibility, so show it on a body that plausibly has it.
watch: The leg bends at the knee; say "perfectly straight".
prompt: She lies on her back, her right leg raised perfectly straight with her heel against his forehead, her left leg stretched flat. He kneels upright, one hand steadying her calf and the other on her hip, penetrating her slowly.

## pretzel — Curled missionary / Pretzel
aliases: pretzel, curled missionary
tags: missionary, legs folded, knees together
her: On her back with both legs drawn in and folded onto her stomach, knees together, her pelvis tilted up.
him: Kneeling close, leaning over her folded legs.
hands: His hands rest on her shins, holding her folded legs down; hers are around his neck or on the bed.
faces: Face to face over her knees.
camera: Side profile.
pov: From his eyes over her folded legs, his hands on her shins, her face beyond her knees.
motion: Short deep thrusts into her tilted pelvis.
watch: Her legs unfold; say "folded onto her stomach" and that his hands hold them.
prompt: She lies on her back with both legs drawn in and folded onto her stomach, knees together. He kneels close, leaning over her folded legs with his hands on her shins, penetrating her.

## closed-candle — Crossed legs up / Closed candle
aliases: closed candle, crossed legs up
tags: missionary, legs up, crossed legs
her: On her back, legs raised straight up and crossed over each other at the thighs.
him: Kneeling upright at her hips.
hands: He holds her crossed legs against his chest with both arms; her hands are on the bed.
faces: She looks up past her legs at him.
camera: Side profile.
pov: From his eyes kneeling, her crossed raised legs against his chest on one side of the frame, her face beyond.
motion: Upright thrusts; her crossed thighs stay tight.
watch: The crossing is lost; say "crossed at the thighs" and which leg is in front.
prompt: She lies on her back with both legs raised straight up and crossed at the thighs, right over left. He kneels upright holding her crossed legs against his chest, penetrating her.

## lotus-lying — Lotus missionary (lying)
aliases: lotus missionary, lying lotus
tags: missionary, lotus position, crossed legs
her: On her back with her legs crossed in the yoga lotus position, each foot on the opposite thigh, her pelvis tilted up. Not the seated lotus.
him: Lying or kneeling above her.
hands: His hands are on the bed beside her; hers on his chest.
faces: Face to face.
camera: High angle from beside her head.
frame: wide 16:9 (in 9:16 the bodies get stood or sat upright)
pov: From his eyes above her, her crossed legs at the bottom of the frame, her face above them.
motion: Slow grinding; her crossed legs stay locked.
watch: It becomes a seated lotus; say "lying on her back".
prompt: She lies on her back with her legs crossed in a lotus position, each foot resting on the opposite thigh, her pelvis tilted up. He lies over her on his forearms, penetrating her with slow grinding thrusts.

## standing-face-to-face — Standing face to face
aliases: standing face to face, standing against the wall, standing congress
tags: standing sex, against wall, leg up, face to face
her: Standing with her back against a wall, facing him, one leg raised and hooked around his hip, the other foot on the floor.
him: Standing facing her, knees slightly bent to bring his hips under hers.
hands: One of his hands holds her raised thigh, the other is on the wall beside her head; her arms are around his neck.
faces: Face to face, kissing or foreheads together.
camera: Side profile, full figure.
pov: From his eyes, her face close in front, her raised thigh held by his hand at the bottom of the frame.
motion: Upward thrusts; her raised leg holds him close.
watch: Both her feet stay on the floor and there is no contact; say which leg is raised and that he holds it.
prompt: She stands with her back against the wall facing him, her right leg lifted and hooked around his hip, her left foot on the floor, her arms around his neck. He stands pressed against her with his knees slightly bent, his left hand under her raised thigh and his right on the wall, penetrating her from below.

## wall-lift — Standing carry / Wall lift
aliases: standing carry, wall lift, carry, upstanding citizen
tags: standing sex, carrying, legs around waist, suspended congress, face to face
her: Lifted off the floor, face to face with him, her thighs gripping his waist and her feet pushing against the wall behind him.
him: Standing with his back against the wall, legs braced, taking her whole weight.
hands: His hands are clasped under her buttocks holding her up; her arms are wrapped around his neck.
faces: Face to face, close, kissing or looking at each other.
camera: Side profile, full figure.
pov: From his eyes, her face at eye level, her arms around his neck; only his hands under her show.
motion: He lifts and lowers her on him; she pushes off the wall with her feet.
watch: She floats with no support; name his hands under her and her feet on the wall.
prompt: He stands with his back against the wall, holding her up face to face with his hands clasped under her buttocks. Her arms are around his neck, her thighs grip his waist and her feet push against the wall behind him. He lifts and lowers her on him.

## doggy — Doggy style
aliases: doggy, doggystyle, doggy style, on all fours
tags: doggystyle, all fours, from behind, looking back
her: On her hands and knees on the bed, back arched, knees apart, hips higher than her shoulders.
him: Kneeling upright behind her, his knees between hers.
hands: His hands grip her hips or pull her shoulders back; her hands are flat on the bed or gripping the sheets.
faces: She looks back over her shoulder at him, or down at the bed with her hair falling forward; he looks down at her back.
camera: Three-quarter rear at bed height, or side profile; front angle for her face.
pov: From his eyes kneeling behind her, looking down along her arched back to her face turned back over her shoulder; his hands on her hips at the bottom corners.
motion: Thrusts from behind; her body rocks forward and her breasts sway below her.
watch: He ends up beside her instead of behind; say "directly behind her, his knees between hers".
prompt: She is on her hands and knees on the bed, back arched, knees apart and hips raised, looking back over her shoulder. He kneels upright directly behind her, his knees between hers and his hands gripping her hips, penetrating her from behind.

## standing-doggy — Standing doggy / bent over
aliases: standing doggy, bent over, standing rear, standing rear entry, standing lear
tags: standing doggystyle, bent over, from behind
her: Standing and bent forward at the hips, feet apart and on the floor, back arched, hips pushed back.
him: Standing behind her, close.
hands: Her hands are braced on a bed, table or wall; his grip her hips or hold her hair.
faces: She looks forward or back over her shoulder; he looks down at her.
camera: Side profile, full figure, or three-quarter rear; a mirror in front of her shows her face.
pov: From his eyes standing behind her, looking down at her arched back, his hands on her hips, her face looking back over her shoulder.
motion: Thrusts from behind; her hands brace against each one.
watch: Her torso comes upright; say "bent forward at the hips" and what her hands brace on.
prompt: She stands bent forward at the hips with her hands braced on the edge of the bed, feet apart and back arched. He stands close behind her gripping her hips, penetrating her from behind.

## prone-bone — Prone bone
aliases: prone bone, face down
tags: prone bone, lying on stomach, from behind
her: Lying flat face down, legs straight or slightly apart.
him: Lying on top of her from behind, his legs between or outside hers.
hands: He is propped on his forearms or his hands hold her wrists above her head; her hands grip the pillow.
faces: Her cheek is on the pillow, turned toward the camera; his face is by her ear.
camera: Side profile at bed level.
frame: wide 16:9 (in 9:16 the bodies get stood or sat upright)
pov: From his eyes above her back, her face turned to the side on the pillow, his forearms either side.
motion: Pressing thrusts from behind; her body flattens into the bed.
watch: Same as flatiron: keep her face turned toward the camera.
prompt: She lies flat face down with her legs straight and slightly apart, gripping the pillow, her cheek turned toward the camera. He lies on top of her from behind, propped on his forearms, penetrating her from behind.

## rear-animal — Rear-entry variations
aliases: rear entry variations, animal positions
tags: from behind, plus the base position's tags
her: Any rear-entry posture (on all fours, bent over, kneeling upright, lying).
him: Behind her, moving like the animal the scene names: quick and short (cat), heavy and slow (boar), mounting from above (horse).
hands: As in the base position chosen.
faces: As in the base position chosen.
camera: Side profile or three-quarter rear.
pov: As in the base rear-entry position chosen.
motion: The rhythm is the variation. Name it explicitly.
watch: "Like a tiger" means nothing to the model; describe the movement itself.
prompt: Pick the rear-entry body position from doggy, standing-doggy or prone-bone, then describe his rhythm explicitly (fast and shallow, slow and heavy, mounting from above).

## cowgirl — Cowgirl
aliases: cowgirl, woman on top, riding
tags: cowgirl position, woman on top, straddling
her: Kneeling astride his hips facing his head: her knees on the bed on either side of his waist, her shins flat on the bed behind her, sitting upright, controlling the rhythm.
him: Lying on his back, legs straight.
hands: Her hands on his chest; his on her hips or breasts.
faces: She looks down at him; he looks up at her.
camera: Low angle from the foot of the bed looking up along his legs (tested: the best framing for this position). Not an exact side profile: her near thigh hides the contact.
pov: From his eyes lying on his back, looking up at her above him; the man is out of frame except his hands on her hips and his penis in the foreground; her knees either side at the bottom corners.
motion: She rides up and down or grinds forward and back; her breasts and hair move with her, his hips lift to meet her.
watch: She ends up sitting beside him; say "astride his hips, one knee either side of him". Tested on Krea 2: with the reverse variant mentioned in the same prompt it drew two women; describe one woman and one position only. Use a portrait frame.
prompt: He lies on his back with his legs straight. One woman kneels astride his hips facing him, her knees on the bed on either side of his waist and her shins flat behind her, sitting upright with her hands on his chest, riding him up and down and setting the rhythm herself.

## reverse-cowgirl — Reverse cowgirl
aliases: reverse cowgirl, reverse riding
tags: reverse cowgirl position, woman on top, straddling, facing away
her: Kneeling astride his hips facing his feet: her knees on the bed on either side of his waist, her shins flat behind her, sitting upright, her back to his face.
him: Lying on his back, legs straight, head on the pillow.
hands: Her hands rest on his thighs or knees; his hands hold her buttocks or her waist.
faces: She faces the camera (and his feet), eyes half closed or looking back over her shoulder; he looks at her back.
camera: From in front of her at bed height, past his feet, so her face, body and the contact are seen; or a low three-quarter front.
pov: From his eyes lying on his back, looking along his body at her back and buttocks; the man is out of frame except his hands on her hips and his penis in the foreground; her face turned back over her shoulder.
motion: She rides up and down or grinds forward and back, leaning on his thighs; her hair swings across her back.
watch: She turns to face him and it becomes cowgirl; say "facing his feet, her back to his face" every time.
prompt: He lies on his back with his legs straight. She kneels astride his hips facing his feet, her knees either side of his waist and her shins flat on the bed, her back to his face and her hands on his thighs, riding him up and down while she looks toward the camera.

## arched-cowgirl — Arched cowgirl (leaning back)
aliases: arched cowgirl, leaning back cowgirl
tags: cowgirl position, woman on top, arched back, leaning back
her: Kneeling astride his hips facing his head, her torso leaning far back in an arch, her hands planted on the bed behind her (beside his legs) or on his shins, her chest pushed up and her head tipped back.
him: Lying on his back, knees slightly bent to give her shins something to lean on.
hands: Her hands on the bed behind her or on his knees, carrying her weight; his hands on her hips or her waist.
faces: Her head tips back, throat exposed, eyes closed; he looks up along her arched body.
camera: Side profile at bed height (the arch reads best from the side), or low from the foot of the bed.
pov: From his eyes on his back, looking up at her arched body, her chin tipped to the ceiling; only his hands on her hips show.
motion: She rocks her hips forward and back in slow grinding strokes; her arched torso stays still.
watch: She sits upright and it becomes plain cowgirl; name the backward lean and that her hands behind her take the weight.
prompt: He lies on his back with his knees slightly bent. She kneels astride his hips facing him, leaning far back in an arch with her hands planted on the bed behind her, chest pushed up and head tipped back, grinding her hips forward and back on him.

## cowgirls-helper — Cowgirl's helper
aliases: cowgirl helper, cowgirls helper, cowgirl's helper
tags: cowgirl position, woman on top, squatting, lifted hips
her: Squatting over his hips facing him, feet flat on the bed either side of his waist, knees wide, her hands on his chest.
him: Lying on his back, his hands under her buttocks lifting and lowering her.
hands: His hands cup her buttocks and do the lifting; her hands on his chest for balance.
faces: Face to face, she looks down at him, mouth open; he looks up at her.
camera: Low angle from the foot of the bed between his feet, or three-quarter front.
pov: From his eyes on his back, her squatting body above, his hands under her buttocks at the bottom corners.
motion: He lifts her up and drops her down on him in a steady rhythm; her breasts bounce.
watch: Without his hands under her she just squats; say whose hands carry her weight. Tested on Krea 2 with abstract geometry: wrong anatomy (a stray penis, a man not inside her, bodies in impossible positions). Describe the picture concretely: the camera, where each body lies in the frame, which penis is in which opening, one penis per man at his own groin.
prompt: Side view of the bed at hip height. He lies flat on his back along the bed, his head on the pillow at the left of the frame and his legs toward the right. She squats astride his hips facing his head, her feet flat on the bed on either side of his hips, knees wide, her hands on his chest. His penis, attached at his groin under her, is inside her vagina; it is his only penis and nothing else lies on his body. His hands cup her buttocks, lifting and lowering her.

## rider-on-fire — Rider on fire
aliases: rider on fire
tags: reverse cowgirl, woman on top, lying forward, facing away
her: On top of him facing his feet, her torso lying forward along his legs, her knees on the bed either side of his hips, her chest close to his shins.
him: Lying on his back, legs straight and together.
hands: Her hands hold his ankles or the bed beside his feet; his hands are on her buttocks or her lower back.
faces: Her face is down by his knees, turned toward the camera; he looks down at her back.
camera: Side profile at bed height, full length of both bodies: his head on the pillow at the left edge of the frame, her head at the right edge near his feet.
pov: From his eyes on his back, looking along his body at her back and buttocks lying forward over his legs; only his hands on her hips show.
motion: She slides her body forward and back along his legs; small deep strokes.
watch: Tested on Krea 2: she came back lying forward face to face on his chest. Say she faces his feet, her head down near his feet and her buttocks toward his face.
prompt: Side view of a bed. He lies on his back with his head on the pillow at the left of the frame and his legs straight together toward the right. She is on top of him the other way round: her buttocks over his hips and toward his face, her back to him, her torso lying forward along his legs so that her head is at the right of the frame near his feet, her face turned to the camera, her hands holding his ankles. Their heads are at opposite ends of the bed. She slides forward and back on him.

## missionary — Missionary
aliases: missionary, classic missionary, man on top
tags: missionary, on back, spread legs, man on top, face to face
her: On her back on the bed, head on the pillow, thighs apart and knees bent, feet flat on the bed or around his legs.
him: Lying over her between her thighs, propped on his forearms or straight arms, his legs straight behind him.
hands: His forearms on the bed either side of her head; her hands on his back or shoulders.
faces: Face to face, close; she looks up at him or closes her eyes, he looks down at her.
camera: Side profile at bed height, hip-to-head framing; or high over his shoulder onto her face.
pov: From his eyes above her, looking down at her face on the pillow and her body; the man is out of frame except his forearms either side and his penis at the bottom; her bent knees at the bottom corners.
motion: Steady thrusts from his hips; her knees rise and her body shifts up the bed with each one.
watch: His body hides hers entirely; use side profile or his forearms propped so the space between them shows.
prompt: She lies on her back with her head on the pillow, thighs apart and knees bent. He lies over her between her thighs, propped on his forearms either side of her head, penetrating her with steady thrusts while they look at each other.

## lifted-missionary — Lifted missionary
aliases: lifted missionary, hips lifted missionary
tags: missionary, on back, lifted hips, kneeling
her: On her back with only her shoulders and head on the bed; her hips are lifted off the bed in his hands, her legs resting on his thighs or wrapped around his waist.
him: Kneeling upright between her thighs, sitting slightly back on his heels.
hands: His hands under her lower back or buttocks hold her hips up off the bed; her hands grip the sheets above her head.
faces: She looks up at him, head back on the pillow; he looks down at her.
camera: Side profile at bed height so the gap under her lifted hips shows.
frame: wide 16:9 (in 9:16 the bodies get stood or sat upright)
pov: From his eyes kneeling, looking down at her lifted hips in his hands and her face on the pillow; the man is out of frame except his hands and penis.
motion: He pulls her hips onto him and back; her body arcs.
watch: Her hips sink back to the bed; name his hands holding her hips up and the gap beneath them.
prompt: She lies on her back with only her shoulders on the bed, her hips lifted off it in his hands and her legs resting on his thighs. He kneels upright between her thighs, holding her raised hips and pulling her onto him.

## mating-press — Mating press
aliases: mating press
tags: mating press, legs up, folded, deep penetration, man on top
her: On her back, her legs folded up with her knees near her shoulders and her calves resting on his shoulders or her feet pointing to the ceiling.
him: On top of her, his legs straight behind him and his toes on the bed, his weight pressing down onto her through his arms planted either side of her.
hands: His hands planted on the bed beside her shoulders, or pinning her ankles back; her hands on his back or the backs of her own thighs.
faces: Face to face, close; she looks up, mouth open.
camera: Side profile at bed height, or low from behind his feet so the contact shows under him.
frame: wide 16:9 (in 9:16 the bodies get stood or sat upright)
pov: From his eyes above her, looking down past her raised legs at her face; only his arms planted either side show.
motion: Heavy downward thrusts from above, his whole weight dropping into her; slow and deep.
watch: Her legs drop flat; name her knees by her shoulders and that his weight holds them there.
prompt: She lies on her back with her legs folded up, knees near her shoulders and calves on his shoulders. He is on top of her, legs straight behind him and arms planted either side of her, pressing his weight down and thrusting deep from above.

## piledriver — Piledriver
aliases: piledriver, pile driver
tags: piledriver, legs over head, upside down, from above
her: Upper back and shoulders on the bed, her hips raised high above her head with her legs folded over her so her knees are near her face; her pelvis points at the ceiling.
him: Standing (on the bed or floor) or squatting over her raised hips, facing the same way she faces, his feet either side of her shoulders.
hands: His hands hold her hips or ankles; her hands support her lower back or hold her knees.
faces: Her face looks up between her knees; he looks down at her.
camera: Side profile, full figure; the vertical line of her legs and his body should read clearly.
pov: From his eyes above, looking straight down at her upturned hips and her face between her knees; the man is out of frame except his hands and penis.
motion: He drops straight down into her from above; slow, heavy and vertical.
watch: Her hips sink and it becomes mating press; say her hips are raised above her head and her weight rests on her shoulders.
prompt: She rests on her shoulders and upper back with her hips raised high above her head and her legs folded over her, knees by her face. He squats over her raised hips with his feet either side of her shoulders, holding her hips and penetrating her from straight above.

## butter-churner — Butter churner
aliases: butter churner
tags: legs over head, upside down, squatting, from above
her: Upper back and shoulders on the bed, hips lifted above her head, legs open and folded back so her feet are near her head.
him: Squatting over her raised pelvis facing her face (the opposite of piledriver), knees bent, his feet either side of her ribs.
hands: His hands hold the backs of her thighs; her hands hold her own ankles or brace her lower back.
faces: She looks up at him between her spread legs; he looks down at her face.
camera: Side profile, full figure.
pov: From his eyes squatting, looking down at her upturned hips and her face beyond them; only his hands on her thighs show.
motion: He moves straight up and down from his squat, like churning; slow and deep.
watch: Tested on Krea 2: it came back as plain missionary. Say she is upside down on her shoulders with her hips above her head pointing at the ceiling, and he squats over them.
prompt: She is upside down on her shoulders: her shoulders and head on the bed, her hips lifted high above her head pointing at the ceiling, her legs spread and folded back over her so her feet are beside her head. He squats over her upturned pelvis with his feet on the bed beside her shoulders, facing her face, his hands on the backs of her thighs, moving straight down into her from above.

## wheelbarrow — Standing wheelbarrow
aliases: wheelbarrow, standing wheelbarrow
tags: standing sex, from behind, legs held up, legs around his waist, hands on floor, suspended
her: Face down: her chest and belly face the floor and her back faces up toward him. Hands flat on the floor, arms straight like the top of a push-up, her body held horizontal off the floor, her legs held up by him around his waist.
him: Standing behind her, legs apart, holding her thighs at his hips.
hands: His hands grip her thighs at his waist; her hands are flat on the floor carrying her upper body.
faces: She looks at the floor or forward toward the camera, hair hanging down; he looks down at her back.
camera: Side profile, full figure, low.
frame: wide 16:9 (in 9:16 the bodies get stood or sat upright)
pov: From his eyes standing behind her, looking down along her horizontal back to her hands on the floor; his hands on her thighs at the bottom.
motion: He thrusts from behind while holding her legs; her arms brace against each thrust.
watch: Tested on Krea 2: with "wheelbarrow" in the prompt it drew a garden wheelbarrow and left her feet on the floor. Without the word it lifted her legs but turned her face up, braced on her hands behind her. Never write the word; say she is face down like the top of a push-up, chest to the floor, legs held at his hips.
prompt: She is face down, holding herself up on straight arms like the top of a push-up with her hands flat on the floor, her chest facing the floor and her back toward him, her body horizontal and her legs lifted off the floor around his waist. He stands behind her gripping her thighs at his hips, penetrating her from behind.

## seated-wheelbarrow — Seated wheelbarrow
aliases: seated wheelbarrow
tags: seated sex, from behind, legs around his waist, hands on floor
her: Hands on the floor in front of the bed, her legs bent around his waist, her hips on his lap, facing away from him.
him: Sitting on the edge of the bed, feet on the floor, holding her hips on his lap.
hands: His hands hold her hips or waist; her hands are flat on the floor.
faces: She faces the floor or forward; he looks down at her back.
camera: Side profile, full figure.
pov: From his eyes sitting, looking down along her back to her hands on the floor; his hands on her hips.
motion: He rocks her hips on his lap; small strokes.
watch: Tested on Krea 2: it came back as a face-to-face embrace on his lap. Say she faces away, bent down with her hands on the floor and her chest toward the floor. Never write "wheelbarrow": the model draws the object.
prompt: He sits on the edge of the bed with his feet on the floor. She faces away from him, bent forward and down: her hands flat on the floor in front of the bed, arms straight, her chest toward the floor and her head low, while her hips rest on his lap and her legs wrap back around his waist. Her back is toward him. He holds her hips and rocks her on him.

## lotus — Lotus (seated, face to face)
aliases: lotus, lotus face to face, seated lotus, yab yum
tags: lotus position, seated, face to face, legs wrapped, intimate
her: Sitting in his lap facing him, her legs wrapped around his back with her ankles crossed behind him, her arms around his neck.
him: Sitting cross-legged on the bed, upright.
hands: His hands on her lower back pulling her close; her arms around his neck.
faces: Face to face, foreheads touching or kissing.
camera: Side profile at bed level, full figure.
pov: From his eyes, her face close in front of his, her arms over his shoulders; nothing else of him shows.
motion: Slow rocking together, hips grinding rather than thrusting.
watch: The models separate them; say her legs wrap his back and she sits in his lap.
prompt: He sits cross-legged and upright on the bed. She sits in his lap facing him, her legs wrapped around his back with her ankles crossed behind him and her arms around his neck, their foreheads together as they rock slowly.

## ballerina — Ballerina (standing, one leg high)
aliases: ballerina, bellarina, standing split
tags: standing sex, leg up, flexible, face to face
her: Standing on one foot, her other leg raised straight up and resting on his shoulder, her back against a wall.
him: Standing facing her, close, his knees slightly bent.
hands: He holds her raised leg against his shoulder; her hands hold his shoulders or the wall.
faces: Face to face, close.
camera: Side profile, full figure, so the raised leg reads as a vertical line.
pov: From his eyes, her face in front of him and her raised calf beside his face.
motion: Upward thrusts; she balances on her standing foot.
watch: The raised leg drops to his hip (standing face to face); say her leg is straight up on his shoulder.
prompt: She stands with her back to the wall on her left foot, her right leg raised straight up and resting on his shoulder. He stands facing her with his knees slightly bent, holding her raised leg, penetrating her from below.

## leap-frog — Leap frog
aliases: leap frog, leapfrog, face down ass up
tags: doggystyle, face down, ass up, from behind
her: Knees on the bed, chest, shoulders and cheek down flat on the bed, arms stretched forward or by her sides, hips high.
him: Kneeling or crouching behind her, his knees between hers.
hands: His hands on her hips; hers grip the sheets in front of her.
faces: Her cheek is on the bed turned toward the camera; he looks down at her back.
camera: Side profile at bed height (the steep slope of her back reads best), or three-quarter rear.
pov: From his eyes behind her, looking down the steep slope of her back to her face on the bed; his hands on her hips.
motion: Deep thrusts from behind; her body slides forward on the sheet.
watch: She rises onto her hands (doggy); say her chest and shoulders are flat on the bed.
prompt: She kneels on the bed with her chest, shoulders and cheek pressed flat to the sheet and her hips raised high, arms stretched forward. He kneels directly behind her with his hands on her hips, penetrating her from behind.

## bridge — Bridge (supported)
aliases: the bridge, bridge position
tags: woman on top, straddling, him arched back, squatting
her: Squatting astride his raised hips facing him, her feet flat on the floor either side of his thighs, knees bent wide, her hands on his chest.
him: Arched backward in a supported bridge: his shoulders and upper back resting on the edge of the bed, his feet flat on the floor, knees bent, his hips pushed up level with the bed so his body is a straight ramp from knees to shoulders.
hands: His hands grip the bedcover behind his head or hold her hips; her hands are on his chest for balance.
faces: She looks down at him; his head is tipped back over the edge of the bed.
camera: Side profile at hip height, full figure, so his arched line and the gap under his back read.
pov: No real POV; use the side view.
motion: She moves up and down on his raised hips from her squat; he holds the bridge still.
watch: Tested on Krea 2: a full bridge on hands and feet came out as him lying arched over the bed with her bending over him. Use this supported version (shoulders on the bed edge, feet on the floor) and say his hips are raised level with the bed.
prompt: He arches backward in a supported bridge, his shoulders resting on the edge of the bed and his feet flat on the floor, hips pushed up level with the bed. She squats astride his raised hips facing him, her feet flat on the floor either side of his thighs and her hands on his chest, lowering herself onto him.

## chairman — The chairman
aliases: the chairman, chairman
tags: seated, reverse, facing away, edge of bed
her: Sitting on his lap facing away from him, her feet on the floor between his feet, leaning slightly forward with her hands on his knees.
him: Sitting on the edge of a bed or chair, feet on the floor apart.
hands: His hands on her waist guiding her; her hands on his knees.
faces: She faces the camera; he looks over her shoulder or at her back.
camera: From in front of her at chair height, full figure.
pov: From his eyes seated behind her, looking at her back and over her shoulder; his hands on her waist.
motion: She bounces and grinds on his lap, using her feet on the floor.
watch: Tested on Krea 2: she came back sitting face to face. Say facing away, her back against his chest, both facing the camera, his face behind her shoulder.
prompt: He sits on the edge of the bed with his feet apart on the floor. She sits on his lap facing away from him, her back against his chest, both of them facing the same way toward the camera; her feet are on the floor between his, her hands on his knees, and his face is behind her shoulder. She moves up and down on him while he guides her waist.

## caboose — Caboose
aliases: caboose
tags: seated, spooning, facing away, intimate
her: Sitting between his legs on his lap, facing away from him, leaning back against his chest, her legs over his thighs.
him: Sitting up on the bed, leaning back on one hand or against the headboard, legs out in front.
hands: His free hand around her waist or on her breast; her hands on his thighs.
faces: Her head leans back on his shoulder, face toward the camera; his face beside hers.
camera: From the front, at the foot of the bed, facing them: her face and chest toward the camera with his face just behind and above her shoulder; both faces look toward the camera.
pov: From his eyes over her shoulder, looking down her body; his arm around her waist.
motion: Slow rocking, her back sliding against his chest.
watch: Tested on Krea 2: she came back facing him. Say facing away toward the camera, her back against his chest, his arm around her from behind.
prompt: Seen from the foot of the bed, facing them. He sits up against the headboard with his legs out in front. She sits on his lap in front of him with her back against his chest, so her face, breasts and belly face the camera and his face is just behind her shoulder; her head rests back on his shoulder, her legs lie over his thighs, and his arm wraps around her waist from behind. Both of them look toward the camera. She rocks slowly on him.

## seashell — Seashell
aliases: seashell, sea shell
tags: missionary, legs up, folded, ankles crossed, flexible
her: On her back with her legs raised and folded back, ankles crossed behind or above her head (or as far back as possible), her body curled like a shell.
him: Lying or kneeling on top of her, leaning his weight onto her folded legs.
hands: His hands on the bed either side of her; hers holding her crossed ankles.
faces: Face to face, very close, because she is folded up toward him.
camera: Side profile at bed height.
frame: wide 16:9 (in 9:16 the bodies get stood or sat upright)
pov: From his eyes above her, her face framed by her crossed legs; only his arms either side show.
motion: Small deep thrusts; her folded body rocks with each.
watch: Her legs uncross and spread (mating press); say ankles crossed and legs folded back.
prompt: She lies on her back curled up with her legs folded back and ankles crossed above her head, holding her ankles. He leans over her onto her folded legs, hands on the bed either side, thrusting deep and close.

## pinball-wizard — Pinball wizard
aliases: pinball wizard
tags: missionary, bridge, raised hips, kneeling
her: On her back with her feet flat on the bed and her hips pushed up into a bridge, her shoulders on the bed.
him: Kneeling between her feet, hips level with her raised hips.
hands: His hands support her lower back and hips; her hands flat on the bed beside her.
faces: She looks up at him, head back; he looks down at her.
camera: Side profile at bed height, so her raised bridge reads.
frame: wide 16:9 (in 9:16 the bodies get stood or sat upright)
pov: From his eyes kneeling, looking down at her bridged hips in his hands and her face beyond; only his hands and penis show.
motion: He thrusts while she holds the bridge; her hips push up to meet him.
watch: Her hips drop; say her feet push her hips up into a bridge and his hands support them.
prompt: She lies on her back with her feet flat on the bed and pushes her hips up into a bridge. He kneels between her feet, his hands supporting her raised hips, penetrating her while she holds the arch.

## valedictorian — Valedictorian
aliases: valedictorian
tags: missionary, legs up, spread legs, holding ankles
her: On her back with both legs raised straight and spread wide in a V, holding her own ankles (or he holds them).
him: Kneeling upright between her spread legs.
hands: Her hands (or his) hold her ankles wide apart; his other hand on her hip.
faces: She looks up at him between her raised legs.
camera: Side profile, or from behind his shoulder looking down between her legs.
pov: From his eyes kneeling, her raised legs spread in a V either side of the frame, her face between them; the man is out of frame except his penis.
motion: Steady thrusts; her held legs stay wide.
watch: Her legs drop or close; say both legs straight up and spread, ankles held.
prompt: She lies on her back with both legs raised straight up and spread wide in a V, holding her ankles. He kneels upright between her legs, penetrating her with steady thrusts.

## tabletop — Tabletop
aliases: tabletop, table top, on the table
tags: edge of table, standing, missionary, legs spread
her: Lying back on a table with her hips at its edge, legs spread and raised around his waist or resting on his arms.
him: Standing at the table's edge between her legs, hips level with hers.
hands: His hands grip her hips or thighs; her hands grip the table edges.
faces: She looks up at him or tips her head back over the table; he looks down at her.
camera: Side profile at table height, full figure for him.
frame: wide 16:9 (in 9:16 the bodies get stood or sat upright)
pov: From his eyes standing, looking down along her body on the table; his hands on her thighs.
motion: He thrusts standing; the table shakes.
watch: She sits up; say she lies back on the table, hips at the edge.
prompt: She lies back on a sturdy table with her hips at its edge and her legs spread around his waist. He stands at the edge between her legs, gripping her hips, penetrating her.

## corkscrew — Corkscrew
aliases: corkscrew
tags: side, edge of bed, legs together, standing
her: Lying on her side at the edge of the bed, legs together and bent at the knees, hips at the edge.
him: Standing or kneeling at the edge of the bed behind her hips.
hands: His hands on her top hip and thigh; her hands under the pillow or gripping the cover.
faces: She looks back at him over her shoulder or toward the camera.
camera: From the end of the bed at hip height, or above.
pov: From his eyes standing, looking down at her side-lying body, her face turned back; his hand on her hip.
motion: He thrusts from standing; her closed legs keep it tight.
watch: She rolls onto her back; say on her side, legs together.
prompt: She lies on her side at the edge of the bed with her legs together and bent, hips at the edge. He stands at the bedside behind her hips, one hand on her top thigh, penetrating her.

## stand-and-deliver — Stand and deliver
aliases: stand and deliver
tags: standing, edge of table, legs on shoulders
her: Lying back on a high table or counter with her hips at the edge and her legs straight up resting on his shoulders.
him: Standing at the edge, her calves on his shoulders.
hands: His hands hold her thighs against him; hers grip the edge.
faces: She looks up at him between her legs; he looks down.
camera: Side profile at table height.
frame: wide 16:9 (in 9:16 the bodies get stood or sat upright)
pov: From his eyes standing, her calves beside his face and her body beyond on the table.
motion: Deep standing thrusts.
watch: Her legs slip down; say her calves rest on his shoulders.
prompt: She lies back on a high counter with her hips at the edge and her legs straight up on his shoulders. He stands at the edge holding her thighs, penetrating her deep.

## sixty-nine — 69
aliases: 69, sixty nine, sixty-nine
tags: 69, mutual oral sex, cunnilingus, fellatio
her: Lying on top of him, reversed (her head at his hips), her knees either side of his head, her mouth on his penis.
him: Lying on his back, his face between her thighs, his mouth on her vulva.
hands: His hands on her buttocks pulling her hips down; hers hold his penis or his thighs.
faces: Her face over his hips; his face under her hips; neither looks at the camera unless asked.
camera: Side profile at bed height, both bodies in full.
frame: wide 16:9 (in 9:16 the bodies get stood or sat upright)
pov: From his eyes under her, looking up at her hips above his face, her body stretched toward his feet.
motion: Both heads move; slow rhythm.
watch: Tested on Krea 2: she came back lying the same way round, kissing his face. Say their bodies point in opposite directions, her head at his hips and her feet beside his head.
prompt: He lies on his back. She lies on top of him upside down relative to him: their bodies point in opposite directions, her head at his hips and her feet beside his head. Her knees are either side of his head and her mouth is on his penis, while his face is between her thighs with his mouth on her vulva and his hands on her buttocks. Tag: oral sex, cunnilingus, fellatio.

## face-sitting — Face-sitting
aliases: face sitting, facesitting, sitting on his face
tags: face sitting, cunnilingus, oral sex, woman on top
her: Kneeling astride his face, her knees either side of his head, facing his body or the headboard, sitting upright.
him: Lying on his back, his mouth on her vulva.
hands: Her hands on the headboard or his chest; his hands on her thighs or buttocks.
faces: She looks down or tips her head back, eyes closed; his face under her.
camera: Side profile at bed height, or three-quarter front on her.
pov: From his eyes under her, looking up at her body above, her thighs either side of the frame.
motion: She grinds slowly on his mouth.
watch: She sits on his chest; say her knees either side of his head and her vulva on his mouth.
prompt: He lies on his back. She kneels astride his face, knees either side of his head, sitting upright with her hands on the headboard, grinding slowly on his mouth. Tag: oral sex, cunnilingus, face sitting.

## straddle-all-fours — Squatting straddle on all fours
aliases: straddle on all fours, straddle on all four, squatting doggy, crouching doggy
tags: doggystyle, all fours, from behind, squatting, from above
her: On her hands and knees on the floor, facing away from the camera, back arched, knees apart, hips raised higher than her shoulders.
him: Squatting directly over her raised hips, his feet planted on the floor on either side of her knees (her legs between his feet), his knees bent deep, his buttocks above her lower back, so he enters downward at a steep angle. He is above her, not kneeling behind her.
hands: His hands rest on her lower back or grip her hips for balance; her hands are flat on the floor.
faces: She looks forward or back over her shoulder toward him; he looks down at her back.
camera: From behind and slightly to one side at floor level, full figure, her back to the camera; side profile to show his squat and the downward angle.
pov: From his eyes squatting above her, looking steeply down her arched back to her face turned over her shoulder; his hands on her hips at the bottom corners.
motion: He drops his hips downward into her from the squat and rises again; her body rocks forward on her hands.
watch: Tested on Krea 2: he squatted behind her instead of over her. Say his feet are on either side of her knees and his buttocks above her lower back. State vaginal or anal in the same sentence.
prompt: She is on her hands and knees on the floor with her back to the camera, back arched and hips raised. He squats directly over her raised hips with his feet planted on the floor on either side of her knees, his buttocks above her lower back and his hands on her hips, entering her vagina (or anus) steeply downward from above.

## bullseye — Bullseye (seated oral)
aliases: bullseye, bull's eye, bulls eye
tags: oral sex, cunnilingus (or fellatio), seated giver, standing receiver
her: (Receiving) Standing in front of him with her feet apart and her legs spread, her hips pushed toward his face, one hand on the wall above his head or in his hair.
him: (Giving) Sitting on the floor or bed leaning back against a wall, relaxed, his face level with her hips, his mouth on her clitoris.
hands: His hands hold the backs of her thighs or her buttocks, drawing her in; her hand braces on the wall above him or rests on his head.
faces: She looks down at him, head tipped back or eyes closed; his face is between her thighs.
camera: Side profile at hip height, full figure for her; or three-quarter from beside her hips.
pov: From his eyes sitting against the wall, looking up at her body above, her spread thighs either side of the frame.
motion: She rocks her hips slowly against his mouth; his head moves little.
watch: Tested on Krea 2: she came back sitting in his lap. Say she stands upright on her feet, does not sit on him, her hips at his face. He sits leaning back against the wall. Roles can swap: the receiver stands, the giver sits leaning back, and with a man receiving it is fellatio with her mouth on the tip of his penis.
prompt: He sits on the floor leaning back against the wall, his legs out in front. She stands upright on her own feet in front of him, straddling his legs, feet apart and knees almost straight, her hips at the height of his face and pushed toward it, one hand on the wall above his head. She does not sit on him. His mouth is on her clitoris and his hands hold the backs of her thighs. Tag: oral sex, cunnilingus.

## dp-cowgirl — DP cowgirl
aliases: dp cowgirl, double penetration cowgirl, cowgirl dp, standard dp
tags: double penetration, threesome, cowgirl position, from behind, vaginal and anal
her: Kneeling astride the first man's hips facing him, knees on the bed either side of his waist, leaning forward with her chest low toward his and her buttocks raised and pushed back.
him: The first man (dark-haired) lies on his back beneath her, in her vagina from below. The second man (blond) kneels upright behind her between the first man's legs, in her anus from behind.
hands: Her hands on the bed either side of the first man's head; the first man's hands on her waist; the second man's hands grip her hips.
faces: She looks down at the first man or back over her shoulder, mouth open; the first man looks up at her; the second man looks down at her back.
camera: Side profile at bed height, wide, all three bodies and both points of contact in view; or low three-quarter rear.
pov: From the second man's eyes kneeling behind her, looking down her back to her face turned over her shoulder, the first man's legs below; only the second man's hands on her hips show.
motion: The man behind thrusts; the man below lifts his hips in counter-rhythm; she rocks between them.
watch: The man behind ends up beside them; say he kneels directly behind her between the first man's legs. Keep the two men's looks distinct.
prompt: The dark-haired man lies on his back. She kneels astride his hips facing him, leaning forward with her chest low and her buttocks raised, and he is in her vagina from below, his hands on her waist. The blond man kneels upright directly behind her between the dark-haired man's legs, gripping her hips, in her anus from behind.

## dp-reverse-cowgirl — Reverse DP cowgirl
aliases: reverse dp cowgirl, dp reverse cowgirl, reverse cowgirl dp
tags: double penetration, threesome, reverse cowgirl position, vaginal and anal
her: Lying back on top of the first man with her back on his chest, facing up and away from him toward his feet, her knees bent and spread, feet on the bed.
him: The first man (dark-haired) lies on his back beneath her, in her anus from below. The second man (blond) kneels between her spread knees facing her, in her vagina from the front.
hands: One of her hands rubs her clitoris, the other holds the second man's arm; the first man's hands hold her waist or breasts from below; the second man's hands on her thighs.
faces: She faces up and toward the second man, head back on the first man's shoulder; the second man looks down at her; the first man's face is beside her head.
camera: Front low angle: the camera on the bed between her spread knees, at hip height, looking straight at both contact points (the blond man's penis in her vagina, the dark-haired man's in her anus just below it); framed from both men's hips up to her face.
frame: wide 16:9 (lying bodies)
pov: From the second man's eyes kneeling, looking down at her spread on top of the first man; only the second man's hands on her thighs show.
motion: Both men thrust in turn; she lies back between them.
watch: UNRELIABLE AS A STILL: tested on Krea 2 and Seedream Flash from side, low and overhead cameras, and neither model drew both penetrations (one man left out or his penis beside her). For a first frame use dp-northern-exposure instead, or open the video on the closest working position and let the motion change it. She sits upright facing the first man (plain cowgirl); say her back lies on his chest and she faces the second man.
prompt: The dark-haired man lies on his back. She lies back on top of him with her back on his chest, facing away from him toward the foot of the bed, knees bent and spread, and he is in her anus from below. The blond man kneels between her spread knees facing her, hands on her thighs, in her vagina from the front, while she rubs her clitoris.

## dp-doggy — Doggy DP
aliases: doggy dp, dp doggy, doggy style dp, double penetration doggy, doggy double penetration
tags: double penetration, threesome, doggystyle, all fours, from behind
her: On her hands and knees, or with her chest lowered, straddling the first man who lies beneath her.
him: The first man (dark-haired) lies on his back under her, in her vagina from below. The second man (blond) crouches over her from behind, feet planted either side, in her anus from above.
hands: Her hands on the bed beside the first man's head; the first man's hands on her waist; the second man's hands on her hips or lower back.
faces: She looks forward or down at the first man; the second man looks down at her back.
camera: Low rear angle: the camera on the bed behind her, at hip height, looking up at both contact points stacked (the dark-haired man below in her vagina, the blond man crouching above in her anus); her face looking back over her shoulder.
pov: From the second man's eyes crouching above her, looking down her back; his hands on her hips.
motion: The crouching man drives down; the man below thrusts up; she braces on her hands.
watch: The crouching man ends up kneeling beside; say he crouches directly over her hips from behind with his feet either side. Tested on Krea 2: this low rear camera drew both penetrations stacked and correct; the wide side view did not.
prompt: The dark-haired man lies on his back. She is on all fours over him, straddling his hips, and he is in her vagina from below. The blond man crouches over her from behind with his feet planted either side of her knees and his hands on her hips, in her anus from above.

## dp-missionary — Missionary DP
aliases: missionary dp, dp missionary, double penetration missionary, missionary double, missionary double penetration
tags: double penetration, threesome, missionary, on back, vaginal and anal
her: On her back on the edge of the bed, hips raised and legs spread and lifted.
him: The first man (dark-haired) crouches over her between her thighs, in her vagina from above. The second man (blond) stands at the edge of the bed, lower, in her anus.
hands: Her hands free, one rubbing her clitoris; the first man's hands on the bed beside her; the second man's hands under her thighs.
faces: She faces up, eyes on the first man; both men look down at her.
camera: Side profile at bed height, wide, both men and both points of contact in view.
pov: From the first man's eyes above her, looking down at her face; only his arms show.
motion: The two men thrust in turn.
watch: The second man disappears behind the first; keep the side profile and say he stands lower at the bed's edge.
prompt: She lies on her back at the edge of the bed with her hips raised and her legs spread and lifted, rubbing her clitoris. The dark-haired man crouches over her between her thighs, in her vagina from above. The blond man stands at the edge of the bed below him, holding her thighs, in her anus.

## dp-king-of-clubs — King of clubs DP
aliases: king of clubs dp, dp king of clubs, king of clubs
tags: double penetration, threesome, woman on top, squatting
her: Squatting over both men's hips where they meet, feet flat on the bed, knees wide, facing one of them.
him: The two men lie on their backs facing each other, their legs crossed over one another so their hips are close together.
hands: Her hands on the nearer man's chest or her own knees, one rubbing her clitoris; their hands on her hips and thighs.
faces: She looks down; both men look up at her.
camera: Side profile at bed height, wide, both men's heads at opposite ends of the frame.
frame: tall 9:16 (upright or upside-down bodies)
pov: No real POV; use the side view.
motion: She rises and sinks on both of them.
watch: Model draws one man; say two men lie facing each other with crossed legs, heads at opposite ends of the bed.
prompt: Two men lie on their backs facing each other, their heads at opposite ends of the bed and their legs crossed over one another so their hips meet. She squats over their joined hips with her feet flat on the bed and her knees wide, taking both of them, one hand rubbing her clitoris.

## dp-spooning — Spooning DP (sandwich)
aliases: spooning dp, dp spooning, sandwich, sandwich dp
tags: double penetration, threesome, spooning, side lying, sandwich
her: Lying on her side between the two men, her top leg lifted and hooked over the front man's hip.
him: The front man (dark-haired) lies on his side facing her, in her vagina. The back man (blond) lies on his side behind her, his chest to her back, in her anus.
hands: The front man's hand on her lifted thigh; the back man's arm around her waist; her hands on the front man's chest.
faces: She faces the front man, eyes closed; the back man's face is at her neck.
camera: Rear low angle: the camera behind the three of them at hip height, looking at her buttocks and both contact points (the front man in her vagina, the back man in her anus); her lifted top leg opening the view.
pov: From the front man's eyes, her face close, the back man's face behind her shoulder.
motion: Both men thrust from the side, short strokes.
watch: UNRELIABLE AS A STILL: tested on Krea 2 and Seedream Flash from side, low and overhead cameras, and neither model drew both penetrations (one man left out or his penis beside her). For a first frame use dp-northern-exposure instead, or open the video on the closest working position and let the motion change it. The back man ends up beside rather than behind; say his chest is against her back.
prompt: Three people lie on their sides in a line. She is in the middle, her top leg hooked over the front man's hip. The dark-haired man lies facing her, in her vagina; the blond man lies behind her, his chest against her back and his arm around her waist, in her anus.

## dp-standing — Standing DP
aliases: standing dp, dp standing, air tight standing
tags: double penetration, threesome, standing sex, suspended
her: Lifted off the floor between the two men, facing the front man, her legs wrapped around the front man's waist, her arms reaching back around the back man's neck.
him: The front man (dark-haired) stands facing her, holding her legs up, in her vagina. The back man (blond) stands behind her, hands under her buttocks, in her anus.
hands: The front man's hands under her thighs; the back man's hands on her buttocks; her arms around the back man's neck.
faces: Her head leans back on the back man's shoulder; the front man looks at her.
camera: Low angle from below and to the side, at the height of her hips, so both contact points under her are in view; her face above, between the two men's heads.
frame: tall 9:16 (upright or upside-down bodies)
pov: No real POV; use the side view.
motion: Both men lift and thrust; she is held between them.
watch: Her feet end up on the floor; say she is lifted off the floor, held between them. Tested on Krea 2: this low camera drew both men entering her from below, correctly.
prompt: She is lifted off the floor between two standing men, facing the dark-haired man in front with her legs wrapped around his waist; he holds her thighs and is in her vagina. The blond man stands behind her with his hands under her buttocks, in her anus, and her arms reach back around his neck.

## dp-piledriver — Piledriver DP
aliases: piledriver dp, dp piledriver, double piledriver
tags: double penetration, threesome, piledriver, legs over head, from above
her: Upside down on her shoulders: shoulders and head on the bed, back vertical, hips lifted straight up above her head, legs spread and folded over toward the bed beyond her head.
him: Two men stand astride her upturned hips facing each other, both squatting downward into her: one (dark-haired) in her vagina, one (blond) in her anus.
hands: The men steady themselves on each other's shoulders or on her thighs; her hands brace her lower back.
faces: She looks up between her legs at them; the two men face each other.
camera: Side view at the height of her raised buttocks, close enough that her upturned pelvis and both men's hips fill the middle of the frame and both contact points (vagina and anus, both entered from above) are in plain view; her face upside down at the bottom of the frame.
frame: tall 9:16 (upright or upside-down bodies)
pov: No real POV.
motion: The two men drop into her in turn, slow and vertical.
watch: Tested on Krea 2: she came back flat on her back. Say she is upside down on her shoulders with her back vertical and hips straight up. Exactly two men. Tested on Krea 2 with abstract geometry: wrong anatomy (a stray penis, a man not inside her, bodies in impossible positions). Describe the picture concretely: the camera, where each body lies in the frame, which penis is in which opening, one penis per man at his own groin. Tested on Krea 2: this close side view at her raised hips drew her upside down with both men entering; expect to need two or three takes.
prompt: Side view of the bed. She is upside down on her shoulders: her head and shoulders on the mattress at the bottom of the frame, her back vertical, her buttocks pointing straight up at the ceiling and her legs spread wide in a V above her. The two men stand on the bed astride her, facing each other, squatting so their hips are at the height of her raised buttocks: the dark-haired man's penis enters her vagina from above and the blond man's penis enters her anus from above. Each man has one penis, at his own groin.

## dp-reverse-piledriver — Reverse piledriver DP
aliases: reverse piledriver dp, dp reverse piledriver, ass to ass dp
tags: double penetration, threesome, piledriver, legs over head
her: On her shoulders with her hips raised above her head, legs spread.
him: The two men stand over her raised hips back to back, their buttocks touching, both squatting downward: one (dark-haired) in her vagina, one (blond) in her anus.
hands: Each man's hands on her thighs or his own knees.
faces: She looks up between her legs; the men face away from each other.
camera: Side view at the height of her raised buttocks, close on her upturned pelvis between the two men's backs-to-each-other hips, both contact points in plain view; her face upside down at the bottom of the frame.
frame: tall 9:16 (upright or upside-down bodies)
pov: No real POV.
motion: They squat down into her in turns, their buttocks bumping.
watch: UNRELIABLE AS A STILL: tested on Krea 2 and Seedream Flash from side, low and overhead cameras, and neither model drew both penetrations (one man left out or his penis beside her). For a first frame use dp-piledriver instead, or open the video on the closest working position and let the motion change it. Tested on Krea 2: she came back flat on her back and the men faced each other. Say she is upside down on her shoulders with her hips straight up, and the men stand back to back facing opposite ends of the bed.
prompt: She is upside down on her shoulders: her shoulders and head on the bed, her back vertical, her hips lifted straight up above her head and her legs spread wide apart. Two men stand astride her upturned hips back to back, facing away from each other toward opposite ends of the bed, their buttocks touching, both squatting downward: the dark-haired man in her vagina and the blond man in her anus.

## dp-sidesaddle — Sidesaddle DP
aliases: sidesaddle dp, dp sidesaddle, side saddle dp, sidesaddle
tags: double penetration, threesome, side lying
her: Lying on her side facing the first man, her top leg lifted over his hip.
him: The first man (dark-haired) lies on his side facing her, in her vagina. The second man (blond) kneels over them from above and behind her, straddling her lower leg, in her anus.
hands: The second man's hands on her top hip; the first man's hand on her back.
faces: She faces the first man; the second man looks down.
camera: Rear angle at hip height, from behind her, looking at her buttocks with her top leg lifted: the blond man's penis in her anus from behind and the dark-haired man's penis in her vagina from the front, both in plain view.
frame: wide 16:9 (lying bodies)
pov: From the second man's eyes above, looking down at her side and the first man beyond.
motion: The man above drives down; the man beside thrusts sideways.
watch: UNRELIABLE AS A STILL: tested on Krea 2 and Seedream Flash from side, low and overhead cameras, and neither model drew both penetrations (one man left out or his penis beside her). For a first frame use dp-doggy instead, or open the video on the closest working position and let the motion change it. The second man ends up lying beside (spooning DP); say he kneels over them from above. Tested on Krea 2 with abstract geometry: wrong anatomy (a stray penis, a man not inside her, bodies in impossible positions). Describe the picture concretely: the camera, where each body lies in the frame, which penis is in which opening, one penis per man at his own groin.
prompt: Side view of the bed. She lies on her left side facing the camera. The dark-haired man lies on his right side facing her, chest to chest, her top leg hooked over his hip, his penis in her vagina. The blond man kneels upright directly behind her, straddling her lower leg, his hips pressed against her buttocks, his penis in her anus. Each man has one penis, at his own groin, and both are inside her.

## dp-wishbone — Wishbone DP
aliases: wishbone dp, dp wishbone, wishbone
tags: double penetration, threesome, legs up, edge of bed, standing
her: On her back at the edge of the bed, both legs raised and spread wide apart like a wishbone.
him: Two men stand side by side at the edge of the bed between her raised legs, each holding one of her legs; one (dark-haired) in her vagina, one (blond) in her anus.
hands: Each man holds one of her ankles; her hands grip the bedcover.
faces: She looks up at them; they look down at her.
camera: Overhead angle from above her chest, looking down along her body between her raised legs to both men's hips at the edge of the bed, so both contact points (vagina and anus, one above the other) are in plain view; her face at the bottom of the frame.
frame: wide 16:9 (lying bodies)
pov: From one man's eyes standing, her raised leg in his hand, the other man beside him.
motion: They alternate: one goes in as the other comes out.
watch: Tested on beta5 (2026-11-30): both men stood beside her raised legs instead of being in her; say each man's hips are pressed against her and which opening he is in. UNRELIABLE AS A STILL: tested on Krea 2 and Seedream Flash from side, low and overhead cameras, and neither model drew both penetrations (one man left out or his penis beside her). For a first frame use dp-missionary instead, or open the video on the closest working position and let the motion change it. One man is dropped; say two men stand side by side, each holding one leg. Tested on Krea 2 with abstract geometry: wrong anatomy (a stray penis, a man not inside her, bodies in impossible positions). Describe the picture concretely: the camera, where each body lies in the frame, which penis is in which opening, one penis per man at his own groin.
prompt: She lies on her back with her buttocks right at the edge of the bed and both legs raised straight up and spread wide in a V. Two men stand on the floor at the edge of the bed, pressed side by side between her raised legs and facing her, their hips touching hers: the dark-haired man on the left holds her left ankle and his penis is in her vagina; the blond man on the right holds her right ankle and his penis is in her anus, just below. Each man has one penis, at his own groin, and both are inside her.

## dp-northern-exposure — Northern exposure DP
aliases: northern exposure dp, dp northern exposure, northern exposure
tags: double penetration, threesome, on back, lying stacked
her: Lying on her back on top of the first man, her back on his chest, legs spread and bent.
him: The first man (dark-haired) lies on his back beneath her, in her anus from below. The second man (blond) lies on top of her, between her legs, in her vagina, propped on his forearms.
hands: The second man's forearms on the bed either side; the first man's hands on her breasts; her hands on the second man's back.
faces: She faces up toward the second man, head on the first man's shoulder.
camera: Side profile at bed height, wide, three bodies stacked.
frame: wide 16:9 (lying bodies)
pov: From the second man's eyes above, her face below, the first man's face beside hers.
motion: Both men thrust; she is pressed between them.
watch: Tested on beta5 at 16:9 (2026-11-30): a second woman appeared at the edge of the frame; open with the three-person count and say "only one woman". The bodies merge in the stack; name each man's position (beneath her, on top of her).
prompt: The dark-haired man lies on his back. She lies on her back on top of him, her back on his chest and her legs spread, and he is in her anus from below. The blond man lies on top of her between her legs, propped on his forearms, in her vagina.

## dp-southern-exposure — Southern exposure DP
aliases: southern exposure dp, dp southern exposure, southern exposure
tags: double penetration, threesome, reverse cowgirl, from behind, crouching
her: Astride the first man in reverse cowgirl, facing his feet, leaning forward with her buttocks raised.
him: The first man (dark-haired) lies on his back, in her vagina from below. The second man (blond) crouches over her from behind (above the first man's chest), in her anus.
hands: Her hands on the first man's thighs; the second man's hands on her hips.
faces: She faces forward toward the first man's feet and the camera; the second man looks down at her back.
camera: From in front of her at bed height, past the first man's feet, wide; or side profile.
frame: tall 9:16 (upright or upside-down bodies)
pov: From the second man's eyes crouching, looking down her back.
motion: The crouching man drives down; the man below lifts his hips.
watch: She turns to face the first man; say facing his feet.
prompt: The dark-haired man lies on his back. She kneels astride his hips facing his feet, leaning forward with her buttocks raised and her hands on his thighs, and he is in her vagina from below. The blond man crouches over her from behind, above the dark-haired man's chest, gripping her hips, in her anus.

## dp-right-angle — Right angle DP
aliases: right angle dp, dp right angle
tags: double penetration, threesome, on back, crossed bodies
her: Lying on her back with her legs open.
him: The first man (dark-haired) lies on his side at a right angle to her, his hips to hers, in her vagina. The second man (blond) crouches or sits over her hips at the other angle, in her anus.
hands: The second man's hands on her knees; the first man's hand on her thigh.
faces: She looks up; the men look down at her.
camera: Overhead angle looking straight down at her hips, so the right angle between the two men's bodies and both contact points are in plain view.
frame: wide 16:9 (lying bodies)
pov: From above.
motion: Both thrust at their angles; short strokes.
watch: UNRELIABLE AS A STILL: tested on Krea 2 and Seedream Flash from side, low and overhead cameras, and neither model drew both penetrations (one man left out or his penis beside her). For a first frame use dp-reverse-right-angle instead, or open the video on the closest working position and let the motion change it. The angle collapses into a line; shoot from above and say "at a right angle to her". Tested on Krea 2 with abstract geometry: wrong anatomy (a stray penis, a man not inside her, bodies in impossible positions). Describe the picture concretely: the camera, where each body lies in the frame, which penis is in which opening, one penis per man at his own groin.
prompt: Side view of the bed. She lies on her back across the middle of the bed with her legs spread and bent. The dark-haired man kneels upright between her thighs facing her, holding her knees, his penis in her vagina. The blond man lies on his side behind and under her hips, his body at a right angle to the dark-haired man's, his hips pressed against her buttocks, his penis in her anus from below. Each man has one penis, at his own groin, and both are inside her.

## dp-reverse-right-angle — Reverse right angle DP
aliases: reverse right angle dp, dp reverse right angle, reverse right angle
tags: double penetration, threesome, on back, facing each other
her: Lying on her back, legs raised.
him: Both men crouch over her hips facing each other, one (dark-haired) in her vagina and one (blond) in her anus.
hands: The men's hands on her thighs and on each other's shoulders for balance.
faces: The men face each other; she looks up at both.
camera: Overhead angle looking straight down at her hips between the two men, both contact points in plain view.
frame: wide 16:9 (lying bodies)
pov: No real POV.
motion: They thrust in turn while facing each other.
watch: Tested on beta5 (2026-11-30): both men stood beside her raised legs instead of being in her; say each man's hips are pressed against her and which opening he is in. Looks like the piledriver DP; keep her lying flat on her back rather than on her shoulders. Tested on Krea 2 with abstract geometry: wrong anatomy (a stray penis, a man not inside her, bodies in impossible positions). Describe the picture concretely: the camera, where each body lies in the frame, which penis is in which opening, one penis per man at his own groin. Tested on Krea 2: the overhead camera drew both men at her correctly; side views left one man out.
prompt: Side view of the bed. She lies on her back with her hips at the middle of the bed and her legs lifted and spread. The two men kneel close against her hips from opposite sides, facing each other across her body, leaning in until their hips meet hers: the dark-haired man, on her left, has his penis in her vagina; the blond man, on her right, has his penis in her anus, just below. Each man has one penis, at his own groin, and both are inside her.

## dp-amazon — Amazon DP
aliases: amazon dp, dp amazon
tags: double penetration, threesome, woman on top, amazon position
her: Squatting on top of the first man, facing him, lowering onto him.
him: The first man (dark-haired) lies on his back with his legs raised and knees bent toward his chest, in her vagina. The second man (blond) kneels behind her (and behind the first man's raised buttocks), in her anus.
hands: Her hands on the first man's knees; the second man's hands on her hips.
faces: She looks down at the first man; the second man looks at her back.
camera: Side profile at bed height, wide.
frame: tall 9:16 (upright or upside-down bodies)
pov: From the second man's eyes behind her, her back and the first man's raised knees beyond.
motion: She sinks on the first man while the second thrusts from behind.
watch: The first man's legs go flat (DP cowgirl); say his knees are bent up toward his chest.
prompt: The dark-haired man lies on his back with his legs raised and knees bent toward his chest. She squats over him facing him, her hands on his knees, and he is in her vagina. The blond man kneels behind her and behind his raised buttocks, gripping her hips, in her anus.

## spitroast-edge — Legs-up spit roast at the bed's edge
aliases: spit roast, spitroast, legs up spit roast, edge spit roast, eiffel tower lying
tags: threesome, spit roast, oral sex, on back, legs up, edge of bed, pov
her: Lying on her back across the bed with her hips at the bed's edge, knees pressed together and pulled up to her chest, feet raised in the air toward the camera; her head turned to the side toward the second man, her mouth on his penis.
him: The first man (dark-haired) stands at the foot of the bed between her raised feet, his hips at the bed's edge, in her vagina. The second man (blond) stands at the side of the bed beside her head, his penis in her mouth.
hands: The first man's hands hold the backs of her thighs; the second man's hand rests on her breast; her hands lie on the sheet beside her.
faces: Her face turned sideways toward the second man, eyes half-closed; the first man looks down at her; the second man looks down at her face.
camera: Three-quarter view from the foot corner of the bed at standing hip height: the dark-haired man standing at the foot in profile, her raised legs and turned face in the middle, the blond man standing beside her head on the far side. Both men fully visible.
pov: From the first man's eyes, standing; only his belly and penis show at the bottom of the frame.
motion: The first man thrusts steadily from standing while she sucks the second man, her raised feet rocking with each thrust.
watch: Tested on beta5 (2026-11-30) with a POV camera: the model drew the POV penetrator AND the dark-haired man standing beside her, three men. Use the three-quarter camera, not POV. Her knees fall open (missionary) halfway; say knees pressed together and pulled to her chest for the whole segment. The second man drifts behind her head out of frame; say he stands at the side of the bed beside her head, in frame. Keep it to two men.
prompt: Three-quarter view from the foot corner of the bed. She lies on her back across the bed with her hips at the edge, knees pressed together and pulled up to her chest, feet raised toward the camera. He stands between her raised feet holding the backs of her thighs, his penis in her vagina, thrusting steadily. The blond man stands at the side of the bed beside her head, his hand on her breast; she turns her head toward him with his penis in her mouth. Each man has one penis, at his own groin.

## face-rest-pov — Penis resting on her face (POV tease)
aliases: face rest, dick on face, penis on face, cock on face, face tease
tags: pov, tease, penis on face, smiling, clothed woman, nude man
her: Sitting on a couch, clothed (a soft knit sweater), looking up at the camera with a big warm smile; her face tilted up.
him: Standing in front of her, nude from the waist down; only his hip, thigh and erect penis show at the edge of the frame. His penis rests across her forehead and hairline, lying along the top of her head.
hands: Her hands in her lap; his hand out of frame.
faces: She smiles brightly straight into the camera, eyes open, playful and affectionate.
camera: POV from the standing man looking down at her face, close-up framing her face and shoulders, his penis entering from the top of the frame and resting on her forehead.
pov: From his eyes; his body is only the hip and thigh at the right edge and the penis across the top of the frame.
motion: Almost still: she smiles and blinks, her shoulders shift slightly, his penis rests and twitches on her forehead.
watch: The penis floats beside her head or is missing; say it rests across her forehead, attached at his groin at the top right of the frame. Keep her clothed and smiling, not in the act.
prompt: POV close-up looking down at her. She sits on a couch in a soft knit sweater, face tilted up, smiling warmly into the camera. His erect penis, attached at his groin at the top right of the frame, rests across her forehead and hairline; only his hip and thigh show at the right edge. She blinks and smiles; it rests there and twitches slightly.

## squat-plunge — Squat plunge (face down, ass up, he squats over her and holds her head down)
aliases: squat plunge, plunge from above, prone squat, squatting from above, face down ass up squat, leap frog squat, head down squat, pinned squat
tags: from behind, face down, ass up, squatting, from above, doggystyle, head held down
her: Kneeling with her chest, shoulders and one cheek pressed flat to the ground, her head turned to the side toward the camera, her hips raised high above her shoulders, knees tucked under her and slightly apart, arms lying beside her.
him: Squatting directly over her raised hips with his feet planted on the ground on either side of her knees, knees deeply bent, his buttocks above her lower back, entering her steeply downward from above. He is above her, not kneeling behind her.
hands: He leans forward and his right hand presses the side of her head down onto the bed, his fingers in her hair; his left hand grips her hip. Her hands lie flat on the bed beside her head.
faces: Her face is pinned sideways on the bed under his hand, turned toward the camera, eyes half-closed, mouth open; he looks down at her.
camera: Side profile at bed level, a little toward her head: his squatting legs and the downward contact at the centre, her raised hips under him, his arm reaching down to her head, and her pinned face toward the camera at the side of the frame.
pov: From his eyes squatting above her, looking straight down her arched back to her face turned sideways on the sheet.
motion: He drops his hips downward onto her in steady deep strokes, bouncing on his bent knees; her raised hips absorb each stroke.
watch: Tested on beta5 (2026-11-30) with a rear camera and no head hold: her body flipped orientation halfway and her face hid behind her hips; the side camera and his hand on her head fix both. He ends up kneeling behind her (plain doggy); say he squats over her with his feet on either side of her knees and his buttocks above her lower back. She rises onto her hands (straddle-all-fours); say her chest and cheek stay pressed to the ground. Keep her head pinned with her cheek toward the camera for the whole segment. State vaginal or anal in the same sentence.
prompt: Side profile at bed level. She kneels with her chest, shoulders and cheek pressed flat to the bed, her head turned sideways toward the camera, her hips raised high. He squats directly over her raised hips with his feet planted on either side of her knees and his buttocks above her lower back, leaning forward, his right hand pressing the side of her head down onto the bed and his left hand gripping her hip, entering her vagina steeply downward from above in deep bouncing strokes.

## reverse-legs-up — Reverse cowgirl, legs up (leaning back, legs spread in a V, seen from below)
aliases: reverse legs up, reverse cowgirl legs up, legs up reverse cowgirl, reverse spread, reverse v, spread reverse cowgirl, reverse lean back
tags: reverse cowgirl position, woman on top, facing away, leaning back, legs raised, legs spread, low angle
her: Sitting on his groin facing his feet, her back to his face, her torso upright or leaning slightly back; both legs lifted off the bed and spread wide in a V, knees bent a little, feet in the air on either side; she balances with her hands on his chest or the bed behind her.
him: Lying on his back under her, his thighs spread apart and flat on the bed, his hips lifted slightly up into her.
hands: His hands come up under her and grip her buttocks from below, spreading them, his fingers on the backs of her thighs; her hands are behind her on his chest or the bed.
faces: She faces the camera (and his feet), eyes closed or squinting, mouth open in a moan, brows drawn; his face is out of sight behind her.
camera: Low angle from between his spread thighs at the foot of the bed, looking up past his groin and the contact to her raised V legs, her breasts and her face above; his thighs fill the bottom corners.
frame: wide 16:9 (her spread legs need the width)
pov: From his eyes on his back looking at her back and her buttocks spread in his hands, her legs raised either side; her face turned back over her shoulder.
motion: She bounces up and down on him in short strokes while his hands lift and drop her buttocks; her raised legs bob with each stroke.
watch: Her feet drop back to the bed and it becomes plain reverse cowgirl; say both legs stay raised and spread in the air for the whole segment. She turns to face him; say "facing his feet, her back to his face". His body vanishes under her; say his thighs show at the bottom corners and his hands grip her buttocks. State vaginal or anal in the same sentence.
prompt: Low angle from between his spread thighs at the foot of the bed. He lies on his back. She sits on his groin facing his feet, her back to his face, leaning slightly back with her hands on his chest, both legs lifted off the bed and spread wide in a V in the air; his hands grip and spread her buttocks from below while he penetrates her from beneath and she bounces up and down on him, her face toward the camera.

## sideways-lap — Sideways lap (she sits across his lap on a sofa)
aliases: sideways lap, side lap, lap sit, sitting on his lap, sofa lap, sidesaddle lap
tags: sitting on lap, seated sex, sofa, sideways, breast sucking
her: Sitting sideways across his lap on a sofa, her hips on his groin, her legs together and both feet down on the floor to one side, her torso upright and turned toward him, one arm around his shoulders.
him: Sitting back on the sofa, knees apart and feet on the floor, his head tilted into her chest.
hands: His near arm wraps behind her waist; his other hand rests on her thigh or knee. Her hand rests on his thigh or chest.
faces: His face nuzzles her bare breast, eyes closed; she looks down at him with half-closed eyes, a soft smile.
camera: Front view at seated height, a little to her side, both of them and the sofa in frame.
pov: From his eyes looking up at her breasts and face above him, her thighs across his lap.
motion: She rocks her hips slowly on his lap; he kisses and sucks her breast.
watch: Tested on beta5 (2026-12-02): she slid off to sit beside him after 3 s. Say she sits ON his lap, her hips on his groin, his penis inside her, for the whole segment. She turns to straddle him face to face (lotus); say sideways, both feet to one side. If she is part clothed (blouse open, skirt lifted), describe the clothes in her body text, not "nude".
prompt: He sits back on the sofa with his knees apart. She sits sideways across his lap, her hips on his groin and both feet on the floor to one side, her arm around his shoulders; his arm wraps her waist and his face nuzzles her bare breast while she rocks slowly on him, penetrated from below.

## reverse-lay-back — Reverse lay-back (she lies back on his chest, legs pulled up)
aliases: reverse lay back, reverse lying, lay back reverse cowgirl, reverse missionary, lying reverse cowgirl
tags: reverse cowgirl position, woman on top, facing away, lying back, legs up, legs spread, from below
her: Lying back on top of him, her back on his chest and her head on his shoulder, facing up and toward the camera; her knees pulled up and spread wide toward her shoulders, her feet in the air.
him: Lying on his back under her, his knees bent, penetrating her from below.
hands: His arms hook under her knees and hold her legs up and apart (or his hands hold the sides of her head); her hands spread her buttocks or hold her thighs.
faces: Her face toward the camera, eyes closed or squinting, mouth open; his face beside or behind her head.
camera: From the foot of the bed at hip height, looking straight at the contact, her spread thighs, breasts and face stacked above it.
pov: Not a POV position; use the foot-of-the-bed camera.
motion: He thrusts up into her from below in short strokes; her raised legs shake with each stroke.
watch: She sits up and it becomes reverse cowgirl; say her back stays on his chest. Her feet drop to the bed; say her knees stay pulled up toward her shoulders. State vaginal or anal in the same sentence.
prompt: From the foot of the bed at hip height. He lies on his back with his knees bent. She lies back on top of him facing up, her back on his chest and her head on his shoulder; his arms hook under her knees and hold her legs up and spread wide toward her shoulders while he thrusts up into her from below, her face toward the camera.

## spitroast-lying-three — Lying spit roast with two standing (three men)
aliases: lying spit roast, missionary spit roast, three men, gangbang missionary, two standing one kneeling, missionary with two standing
tags: group sex, threesome, missionary, legs spread, oral, blowjob, handjob, from above
her: Lying on her back on the bed, head turned to one side on the sheet, legs spread wide and bent at the knee.
him: Three men. The first kneels between her spread legs, holding her thighs open, penetrating her. The second stands beside her head on her left, his penis in her mouth. The third stands beside her on her right; she strokes his penis with her hand.
hands: The kneeling man's hands grip the backs of her thighs; her left hand holds the second man's hip; her right hand strokes the third man.
faces: She turns her head to take the second man in her mouth, eyes up toward him; the men's faces are cropped above the chest.
camera: High, from above her knees looking down along her body: the kneeling man's hands at the bottom, her body in the middle, the two standing men's thighs and penises at the top corners.
frame: wide 16:9 (lying body and two men at her sides)
pov: From the kneeling man's eyes looking down along her body, his hands on her thighs, the two standing men at the top corners.
motion: The kneeling man thrusts steadily; she bobs her head on the second man while stroking the third.
watch: Tested on beta5 (2026-12-02): all three men kept their places; she propped half-upright, so say her back and head lie flat on the sheet. Four people strains the model: say "exactly three men and one woman" and give each man his place. If it drops a man or merges them, use spitroast-edge (two men) instead.
prompt: High camera looking down from above her knees. She lies on her back with her legs spread wide. One man kneels between her legs gripping her thighs and penetrating her; a second man stands at her left shoulder with his penis in her mouth; a third stands at her right side while she strokes his penis with her right hand.

## head-hang-throat — Head off the edge (upside-down oral)
aliases: head off the edge, head hang, upside down blowjob, upside-down oral, table edge throat, deepthroat upside down, head over the edge
tags: oral, blowjob, deepthroat, head hanging off edge, upside down, lying on back
her: Lying on her back on a table or bed with her head tipped back over the edge, upside down, her throat stretched straight, her hair hanging to the floor.
him: Standing at the edge by her head, his hips at her face height, his penis in her upturned mouth.
hands: One of his hands rests on her chest or the base of her neck; she grips his wrist or thigh with one hand.
faces: Her face is upside down to the camera, eyes closed, mouth stretched open around him, saliva on her face; his face is out of frame.
camera: Side close-up at the edge: her upside-down face, stretched throat and breasts, his hips and thighs at the right side of the frame.
frame: wide 16:9 (she lies along the table)
pov: From his eyes standing at the edge, looking down her upturned throat and body stretching away on the table.
motion: He pushes his hips slowly forward and back into her mouth; her throat moves with each stroke.
watch: Her head comes up onto the table; say her head hangs back over the edge, upside down, for the whole segment. Her face turns right-way up; say upside down.
prompt: She lies on her back on a wooden table with her head tipped back over the edge, upside down, throat stretched and hair hanging down. He stands at the edge by her head, his penis in her upturned mouth, one hand resting at the base of her neck, pushing slowly in and out while she grips his wrist.

## pov-deepthroat-held — POV deepthroat, head held
aliases: deepthroat held, pov deepthroat, head held blowjob, face fuck pov, hands in her hair, deepthroat pov, deepthroat, deepthroats, deepthroating, face fuck, face fucks, face fucking
tags: oral, blowjob, deepthroat, pov, from above, head held, hair grab
her: Kneeling or lying on her front between his spread thighs, her face pressed down into his groin, his penis fully in her mouth, her lips at its base.
him: Lying or sitting back, thighs spread, only his groin, thighs and hands in frame.
hands: Both his hands grip her hair at the crown and hold her head down; her hands rest flat on his thighs.
faces: Her brows drawn, eyes squeezed shut or looking up, saliva at her lips and chin; her face tilted a little toward the camera so it reads.
camera: POV from above, looking straight down at the top of her head and her face, his hands in her hair.
pov: This is the POV: from his eyes, his hands in her hair at the top of the frame, his thighs at the bottom corners.
motion: He holds her head down, then lets her up a little and presses her down again; she gags and pulls back slightly.
watch: Her face hides under her hair (her identity is lost); say her face tilts toward the camera and her hair is held back in his hands. Keep the penis inside her mouth.
prompt: POV from above. She kneels between his spread thighs with her face pressed into his groin, his penis deep in her mouth; both his hands grip her hair at the crown holding her head down while her hands rest on his thighs, her face tilted toward the camera, saliva on her chin.

## kneeling-blowjob — Kneeling blowjob, hand on her head
aliases: kneeling blowjob, kneeling oral, on her knees, kneeling bj, kneeling facial, leash blowjob, blowjob, blow job, sucks him, sucking him, sucks his cock
tags: oral, blowjob, kneeling, from above, hand on head
her: Kneeling upright on the floor in front of him, her face at his hip height, looking up at him, mouth open.
him: Standing in front of her, close, only his hips, thighs and one arm in frame.
hands: His hand rests on top of her head; her hands rest on his thighs or hold the base of his penis. Optional: a collar and leash, the leash in his other hand.
faces: She looks up at the camera with wide eyes, mouth open, tongue out; his face is out of frame.
camera: High, from just beside his hip looking down at her face, his penis at the left of the frame.
pov: From his eyes looking down at her kneeling face, his hand on her head.
motion: She takes him in her mouth and pulls back, looking up between strokes; his hand guides her head.
watch: She stands up; say she stays on her knees. Her face turns away; say she looks up at the camera.
prompt: High camera beside his hip looking down. She kneels upright on the floor in front of him, looking up with her mouth open; his hand rests on top of her head and her hands hold his thighs while she takes his penis in her mouth and pulls back, looking up between strokes.

## sofa-side-blowjob — Sofa blowjob from the side, head held
aliases: sofa blowjob, couch blowjob, lying beside blowjob, side blowjob, lap blowjob, head in lap
tags: oral, blowjob, sofa, lying on stomach, hand on head, from the side
her: Lying on her front along the sofa beside him, her body stretched out away from him, propped on one elbow, her head over his lap with his penis in her mouth.
him: Sitting back on the sofa, his thighs apart, looking down at her.
hands: His near hand grips the back of her head; her free hand rests on his thigh.
faces: She looks sideways toward the camera with her lips around him; he looks down at her.
camera: Close side view at sofa height from her side: his groin and thigh at the left, her face in profile turned toward the camera, his face above.
frame: wide 16:9 (she lies along the sofa)
pov: From his eyes looking down at her head in his lap, his hand on her head, her body stretched along the sofa.
motion: She bobs her head on him; his hand pushes her head down and lets it up.
watch: Tested on beta5 (2026-12-02): she went on all fours on a bed. Name the sofa in the first sentence and say she lies flat on her front along its seat, her legs stretched out on it. Keep his hand on her head.
prompt: He sits back on the sofa with his thighs apart. She lies on her front along the sofa beside him, propped on one elbow, her head over his lap and his penis in her mouth; his hand grips the back of her head pushing it down and letting it up while she looks sideways toward the camera.
