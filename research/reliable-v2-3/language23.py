"""Authored ordinary-text next-token samples. Last-token prediction is scored."""
LINES = {
"train": """The piano needed another tuning
She folded the napkin in half
The dust settled on his shoulders
His watch ran five minutes fast
The handle came loose on Tuesday
We moved the desk into the shade
The captain checked the wind again
They heard the train approaching
This path leads to the mill
Two sisters shared a room upstairs
She brushed the snow from her coat
The visitor signed the entry book
The market opens early on Saturdays
I left my notes at home
He rested his hand on the rail
Their dog recognized the old whistle
The kettle held enough for everyone
A sudden gust lifted her hat
We could smell bread baking
The drawer slid open easily
Someone counted the glasses twice
Her last letter came from Spain
The footprints led toward the river
They walked around the puddle
A short fence enclosed the garden
Mild rain lasted until midnight
The brush had a wooden handle
She cut the thread with scissors
The library closes before sunset
We found shade under an elm
The bus ticket cost two dollars
He tapped the screen with a finger""",
"dev": """The kitchen clock chimed at eight
We washed the dishes after tea
Her cousin works at the museum
He tied a ribbon around the box
The puppy fell asleep beside me
The carpenter sanded the rough edge
A stone rolled into the gully
They ate lunch behind the barn
Light spilled across the carpet
Our windows face the courtyard
The nurse counted to ten
I saw smoke above the chimney
Their boat leaned against the dock
She ordered a second cup of coffee
The photograph showed a quiet village
Mud clung to the bicycle tires
A lantern marked the campsite
Their notebooks lay open on the floor
He rinsed the paint from the brush
The flower opened early this morning
The watchmaker cleaned the tiny gears
They stepped aside for the stroller
The bakery sold out of rolls
Snow covered the lower branches
She took the middle seat
A bell sounded from the harbor
We saved the scraps for soup
Three steps led to the porch
Her raincoat hung from a peg
The actor smiled at the audience
Steam escaped through the lid
We borrowed a cart for the evening""",
"A": """The team practiced on the lawn
A button dropped into the basket
She opened her umbrella outside
The gardener left before breakfast
We could see the mountain clearly
His pocket contained a broken pencil
Warm air entered through the vent
The doorbell rang during dinner
They marked the trail with ribbons
The smallest suitcase fit underneath
A train arrived from the south
We crossed the street together
The window opened over the alley
Someone planted flowers beside the mailbox
Two ducks paddled under the bridge
The child waved from the balcony
He kept his glasses in a case
The lamp cast shadows on the ceiling
She placed one coin on the counter
The towel dried in the sun
Their table stood near the kitchen
A note was tucked into the envelope
The rain stopped before the parade
Our kitten hid behind the sofa
The artist selected a finer brush
Her footprints vanished at the curb
We took turns reading the story
The guests arrived by taxi
A minute passed in silence
He bought a ticket for tomorrow
The old book smelled of dust
A single candle lit the hallway""",
"B": """A short path circled the pond
The mailbox stood beside the driveway
We walked through the station doors
The letter was dated last spring
She tested the microphone before speaking
A heron landed in the reeds
They carried the boxes upstairs
The cleaner polished the brass handle
I found my key under a chair
The river rose after the storm
The class assembled in the hallway
She wrote the address very slowly
Our cabin overlooked the valley
A wooden spoon rested beside the pan
The ducklings followed their mother
He opened the gate for the horse
The workshop smelled of fresh timber
They wrapped the vase in paper
Warm soup filled the blue bowl
Her next meeting began at noon
The postcard showed a snowy peak
We paused while the ambulance passed
A plane crossed the evening sky
They watched the kettle come to a boil
The audience stood at the end
She planted mint outside the window
A bell announced the final stop
Their coats dried over the radiator
The clerk handed back my change
He found a lantern in the cellar
The curtains moved when the door opened
We sat on the steps until dusk"""
}
LANG = {split: lines.splitlines() for split, lines in LINES.items()}
