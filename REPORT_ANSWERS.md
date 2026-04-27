# Report Answers

These points are ready to rewrite by hand for the FA-2 submission.

## 1. Which segmentation method best isolates the number plate and why?

`Canny + contour detection` gave the best plate localization in our pipeline because it preserved the rectangular plate boundary even when the internal character regions were noisy. Otsu thresholding worked well under uniform lighting, but it failed more often when the vehicle body or background had similar brightness. Adaptive thresholding helped with uneven illumination, but it also introduced extra foreground noise from grills, headlights, and reflections. Region growing was sensitive to the seed position and intensity threshold, so leakage happened when the plate blended into the surrounding vehicle body.

Main challenges:

- strong sunlight or shadows changed the plate brightness
- reflective plates produced glare
- white or yellow vehicle body parts looked similar to the plate
- background clutter such as grills, stickers, and bumper edges created false regions

## 2. Which detector gives more stable corners under noise? How do corners help in bounding box refinement?

`Harris corner detection` was more stable for boundary refinement in this project because it produced a dense set of corner points around plate borders and character junctions. The Hessian-style approximation using SIFT gave fewer but more distinctive keypoints, which was useful for feature description but less consistent for simple box tightening on every sample. Under mild noise, Harris still preserved the main rectangular boundary of the plate, especially after grayscale conversion and smoothing.

Corners help refinement in three ways:

- they highlight the likely plate edges and character intersections
- they help estimate a tighter rectangular boundary around the detected plate
- they reduce loose YOLO boxes by pulling the final box toward the actual plate limits

In our implementation, corner points inside or near the predicted plate were blended with the original YOLO box to produce a refined bounding box.

## 3. What happens when the plate is tilted or blurred?

When the plate is tilted, the detector may still find the region, but OCR quality drops because the character alignment changes and some characters become compressed. When the blur level increases, edge strength decreases, corner count becomes less reliable, and OCR starts merging characters or missing them completely. Motion blur is especially harmful because it smears character strokes horizontally.

Effect on the pipeline:

- segmentation becomes less clean
- contour shape is less rectangular
- corner detection becomes weaker or unstable
- OCR confidence drops and wrong characters are predicted

Possible improvements:

- perspective correction using four detected plate corners
- deblurring or super-resolution before OCR
- training with more tilted and motion-blurred examples
- stronger OCR post-processing using Indian plate format rules

