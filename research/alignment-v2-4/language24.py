"""Independent authored ordinary next-token probes, one sentence per line."""
TEXT = {
"train": """A strong wind blew over the hills
They walked back to the hotel
The musician played a familiar tune
Her fingers were cold from the rain
My bicycle needs a new tire
We paused to catch our breath
A crane lifted the last beam
The river divides the city in half
He measured the distance with a ruler
A dark cloud covered the moon
The clock on the tower was slow
Their photographs came out beautifully
She closed the book and smiled
The festival lasts for three days
A green bus stopped outside the school
He had never learned to swim
The fruit ripened in late summer
She ate the last piece of cake
Tomorrow we leave for the coast
The judge called a short recess
The floor was slippery after cleaning
A single tree stood on the hill
The hikers reached the summit together
We changed trains in the capital
The weather improved during the afternoon
Their parents moved into a smaller house
A blanket covered the sleeping child
They filled the basket with pears
The bench could seat four people
She turned down the volume
Please put the milk in the fridge
The cellar stayed cool in August""",
"dev": """We met outside the concert hall
The professor asked a simple question
Her notebook was full of drawings
I heard a knock at the door
A dog barked in the distance
The building has a flat roof
She waited for the light to change
The gardener watered the vegetable patch
A bridge spans the whole valley
They went to bed before midnight
The floorboards creaked under my feet
A hawk circled above the field
He offered to carry my luggage
The restaurant was crowded on Friday
She left a message on my desk
We took the road through the forest
The museum displayed an ancient statue
Both players shook hands after the game
The map showed the shortest route
We exchanged gifts on the final day
A loud noise woke the baby
The young horse jumped over the fence
She climbed onto the wooden platform
My mother speaks three languages
The paper floated across the room
The last lamp went out at dawn
He sliced the loaf in half
Our towels were still wet
The boat turned toward the harbor
We lined up outside the theater
The play received excellent reviews
The main entrance faces north""",
"A": """The ice cream melted in the heat
They ordered breakfast on the terrace
The editor shortened the final paragraph
Her friend works in a bookstore
A plane landed on the runway
The road was closed for repairs
He repeated the question more slowly
We borrowed chairs from the neighbors
The ferry crosses the lake twice daily
They started the engine in the morning
The carpet was soft underfoot
A leaf fell into my coffee
I found a seat in the back
She kept the letter for many years
The lecture ended with a discussion
An owl watched from a branch
The taller boy raised his hand
We put our bags in the trunk
The waiter brought two glasses of water
A trail of crumbs led outside
He filled the tank with fuel
Her work began early on Monday
A wool scarf covered his neck
The school play opened last night
Fresh bread was cooling on the rack
The family spent a week abroad
Our host lit the fireplace
The trees were bare in winter
She folded the map along the crease
The dentist called the next patient
A child ran across the courtyard
The train reached the city at sunrise""",
"B": """Both hands pointed to twelve
The sea looked calm this evening
We passed through the village at dusk
The music stopped quite suddenly
She remembered his name at last
The dog curled up beside the fire
An old photograph fell from the album
The farmer walked across the pasture
His alarm went off at six
They packed lunch in a cooler
The shelves were lined with books
We watched clouds drift across the sky
The clock was visible from the street
The painter used a small ladder
The sunlight made the water sparkle
She carried the groceries inside
They walked by the river every day
A light breeze stirred the leaves
The guests stayed for another hour
We heard applause from the crowd
My uncle taught me to drive
He ordered tea without sugar
The tide covered most of the beach
She returned to the office after lunch
The guide pointed toward the mountains
He hurried to catch the bus
A brass band led the parade
The curtains were drawn against the sun
They ate dinner by candlelight
She left her shoes by the stairs
The dog slept through the thunder
The last visitor signed the book"""
}
LANG = {name: block.splitlines() for name, block in TEXT.items()}
