# Annotation guideline — human validation of the verifier

Pilot this guideline on 20 development images before labelling the 100 test images. Settle
any wording change before anyone starts the test images.

## Setup

* You see **only the prompt and the image**. You never see the model name, the seed or the
  verifier's verdict. Do not discuss images with the other annotator until both of you have
  exported your labels.
* Open `human/label_test.html` in a browser from inside the project folder and type your
  initials. Use keys **1** pass, **2** fail, **3** cannot tell, **←/→** to move and **n** to add a note.
  When you finish, press **Export CSV** and save the file as `human/labels/test_A.csv` or
  `test_B.csv`.

## The question

**Does the image satisfy every constraint in the prompt?** Judge only the stated constraint.
Ignore image quality, style, realism and extra objects that the prompt does not mention.

| Skill | Pass when | Fail when |
|---|---|---|
| Counting: "a photo of three apples" | exactly N instances of the object are clearly visible. Partly occluded instances count when you can still recognise them. Reflections, pictures-within-pictures and text do not count. | the count is anything other than N, or the object is missing. |
| Colour: "a red car and a blue bench" | **each** named object is predominantly its named colour. Small trims, windows, wheels, shadows and highlights do not matter. | either object is missing, or is mainly a different colour. This includes the colours being swapped, or both objects having the same colour. |
| Spatial: "a dog left of a cat" | judged from the **viewer's frame** in the 2-D image: the centre of A is clearly left of, right of, above or below the centre of B, as the prompt asks. "Above" means higher in the image, even if A is resting on B. | the arrangement is the opposite, or either object is missing. |

## When to choose "cannot tell"

Choose it only when **the image itself** does not decide the question. Examples:

* an object is so ambiguous that you cannot say whether it is the named object;
* the colour sits on the boundary between two of the eight named colours (for example orange
  versus yellow) or the lighting makes it unreadable;
* the two objects are side by side with almost no horizontal offset, or they overlap heavily.

Do not choose "cannot tell" because a decision is hard but possible. In that case, decide.

## Colour names

Use only these eight colours: red, orange, yellow, green, blue, purple, white, black. Treat
gray as white or black, whichever it is closer to. Treat brown as orange when it is light and
black when it is dark, and add a note.

## Adjudication

A third person resolves every image where A and B disagree, using `human/adjudicate.html`, and
exports the result as `human/labels/adjudicated.csv`. The adjudicated label becomes the
reference. Next, `human/taxonomy.html` lists each image where the verifier disagrees with the
reference. Assign each one a single cause: detector miss, hallucination, merge/duplicate,
mask error, colour misread, geometric ambiguity, or genuine human ambiguity.
