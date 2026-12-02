"""New authored next-token prompts. Each line has eight distinct sentences."""
TEXT = {
"train": [
"The baker dusted the wooden board|We hung the lantern above the door|Their ferry arrived just before noon|The dog carried its leash home|Her brother folded the striped blanket|A gust shook the apple tree|Nobody recognized the faded signature|The coffee cooled on the table",
"Several passengers missed the last train|She borrowed a pencil from the clerk|We checked the map before leaving|The old clock struck twelve|Their suitcases stood beside the stairs|Tom wrote the date in blue|Salt dissolved in the warm water|The truck waited at the crossing",
"He trimmed the roses with care|A white sail appeared beyond the rocks|They served soup in small bowls|The mirror reflected the open window|Her keys slipped through the grate|Our neighbor lent us a ladder|The jar was filled with sand|Children drew circles in the snow",
"Someone had already locked the shed|A sparrow landed on the fence|He stitched the tear by hand|The tunnel opened onto a field|We collected shells along the shore|Their boots stood in a row|She wound the string around the parcel|The candles flickered in the breeze"],
"dev": [
"The kettle rattled on the stove|A farmer opened the lower gate|They sorted the envelopes by size|We heard music across the courtyard|The runner tied her left shoe|An acorn fell onto the roof|She returned the atlas to its shelf|Their cousins stayed for dinner",
"The wagon rolled down the slope|He washed the ink from his thumb|A narrow bridge crossed the creek|The tailor measured each sleeve twice|They reached the station before dark|Our cat slept beneath the bench|The moon lit the path ahead|She planted bulbs beside the steps",
"A letter arrived from the coast|The bus turned at the library|They stretched a rope between the posts|We left the chairs in pairs|The shops closed earlier on Sundays|He read the last paragraph aloud|A line formed outside the bakery|The top drawer held spare buttons",
"Her scarf drifted onto the grass|A bell rang beyond the wall|We watched the tide come in|The glass cracked along the edge|That suitcase belongs to my uncle|The swimmer paused at the shallow end|They shared the remaining slice of pie|Fresh paint smelled sharp in the hall"],
"A": [
"The last bus pulled away slowly|Steam rose from the chipped mug|The children stacked stones beside the creek|We could hear the violin upstairs|He hung his hat on a hook|They counted the change at the counter|A narrow trail wound through the pines|Her parcel arrived on Friday",
"The cat followed a patch of sunlight|Fresh butter melted on the toast|She pinned the timetable to the wall|Two cyclists waited by the crossing|The postman left a note downstairs|Our guests admired the yellow curtains|We opened the shutters after breakfast|A faint whistle came from the kitchen",
"The mechanic tightened the loose bolt|They took shelter beneath the awning|The coin slipped behind a cushion|He turned the soil with a spade|The pond froze solid in January|Her boots squeaked on the polished floor|The ferry bell rang three times|A paper bag lay on the bench",
"Someone tapped gently on the glass|The youngest child chose the blue crayon|We signed the card with green ink|The train slowed before the bend|She rinsed the bowl under the tap|They followed footprints through the orchard|The lamps came on at twilight|A squirrel disappeared behind the trunk"],
"B": [
"Her gloves were still damp inside|The barber swept hair from the tiles|A yellow leaf floated downstream|We passed the salt around the table|The driver stopped beside the fountain|He carried the papers under one arm|A fox slipped through the hedge|She paid the fare with coins",
"They hung the washing before breakfast|The dog woke up at sunrise|A chalk mark showed the correct turn|She found the receipt in her purse|We gathered chestnuts in the park|The hallway carpet muffled our footsteps|An empty cup stood near the sink|Their daughter played the final note",
"Ice formed along the window frame|He straightened the picture above the fireplace|All the windows faced the sea|The rain pattered against our tent|Someone left the garden light on|The nurse checked the clock again|Their footsteps echoed down the corridor|A pelican landed beside the pier",
"We peeled the apples after lunch|The twins carried baskets to the market|A gate creaked somewhere behind us|He looked for his cap downstairs|The audience waited for the curtain|She threaded the needle in daylight|They lowered the bucket into the well|A small flame warmed the room"]
}
LANG={split:[sentence for line in lines for sentence in line.split("|")] for split,lines in TEXT.items()}
