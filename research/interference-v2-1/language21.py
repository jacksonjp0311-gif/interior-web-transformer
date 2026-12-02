"""Authored ordinary-language targets, fixed before training or scoring.

Each line has one final next-token target. The domains and lengths vary within each split.
"""
TEXT = {
"train": """The classroom grew quiet when the music stopped
Fold the fabric twice before cutting
The train to the coast leaves tomorrow
Her younger brother prefers green tea
The old bridge crosses a narrow stream
To make ice, cool water below its freezing point
A triangle has three sides
Please put the books back on the shelf
The mechanic listened for a faint rattle
After lunch the visitors returned to the museum
A good map shows the scale
The painter signed her name in the corner
Why were the windows covered with frost?
He checked the address before sending the parcel
By the time we arrived, the show was over
Two halves make a whole
The brown loaf cooled on the counter
Her recipe calls for a pinch of salt
Walk straight ahead until you reach the crossing
Our dog fell asleep under the chair
On clear evenings the mountain is visible from town
The cloth absorbed most of the water
The room feels warmer when the curtains are closed
A sentence usually begins with a capital letter
She left the keys beside the entrance
Listen carefully when the guide gives directions
The youngest singer joined the chorus
Without light, the tunnel was dark
My coat has a pocket on each side
An hour has sixty minutes
We took the short path through the woods
The sky became pink just before sunrise""",
"dev": """The cashier counted the change carefully
When the oven is hot, insert the tray
Some birds migrate before winter
The library closes early on Fridays
A thermometer measures temperature
We left a note on the kitchen table
She answered the question in a whisper
The cloth was dry by evening
Please read the instructions before assembly
A square has four equal sides
Only the tallest trees rose above the fog
They shared the last piece of pie
He paused at the door to tie his shoes
To prevent spills, keep the lid on tight
The clock struck twelve at noon
The crossing was closed while the train passed
Reread the paragraph and find its main idea
The children followed the footprints in the snow
Her handwriting became smaller near the margin
The band started playing as the crowd arrived
Yesterday we planted seeds in a sunny spot
Fresh air drifted through the open window
The runner slowed down at the finish
Each ticket admits one person
A leaf casts a shadow in the sunlight
Use the brakes before entering a sharp turn
The curtains moved in the breeze
Does this path lead to the station?
The concert ended with a quiet song
Rub soap between your hands and rinse
A glacier moves very slowly
The last line of the poem rhymes with the first""",
"A": """The bus was late because the road was icy
Place both feet flat on the floor
By spring the pond had thawed
The word quiet is nearly the opposite of loud
She divided the cake into equal slices
In the northern sky the stars were bright
A minute contains sixty seconds
Please send the invitation before Monday
He sharpened the pencil before the exam
After several tries the puzzle finally made sense
The trail forks just beyond the waterfall
If the cup is full, pour slowly
The author placed a glossary at the end
A bicycle wheel turns around its axle
I put my sweater on before stepping outside
They stayed indoors during the heavy rain
To fold the letter, bring the edges together
Without a battery the clock stopped
The museum offered free admission on Sunday
The boat rocked gently at the dock
Most flowering plants grow toward the light
She saved a seat for her friend
Add the flour a spoonful at a time
The crossing signal changed from red to green
Are the doors on the ground floor locked?
The first paragraph introduces the topic
The children watched the bubbles rise
Wipe the board clean with a damp cloth
Her hat blew off in the wind
When a bell rings, the metal vibrates
The hikers reached the valley after dark
The pianist practised the difficult passage again""",
"B": """Leave the dough covered until it rises
My neighbor always waters the flowers at dawn
The heavy suitcase barely fit in the car
To compare two lengths, use the same unit
She moved the lamp closer to her desk
In autumn many trees lose their leaves
An empty glass weighs less than a full one
They crossed the stream on stepping stones
Please turn the page when the music pauses
The baker set the bread on a wire rack
A compass needle usually points north
We found a shorter route around the hill
The welcome sign hung above the gate
His gloves kept his hands warm
If the path is muddy, take small steps
The lamps came on as the daylight faded
A calendar divides the year into months
Can you hear the waves from the porch?
He underlined the final word in blue
The artist mixed yellow paint with red
The concert tickets sold out by noon
She tied the loose pages with string
The teacher returned the papers in alphabetical order
An echo is a reflected sound
The crew pulled the rope until it was tight
We unpacked the boxes before making dinner
Cold air entered through a crack in the wall
The last guest turned off the lights
Stir the mixture until the sugar dissolves
He spoke slowly so everyone could understand
The city park opens early each morning
A gentle push set the swing in motion""",
}
LANG = {split:text.splitlines() for split,text in TEXT.items()}
