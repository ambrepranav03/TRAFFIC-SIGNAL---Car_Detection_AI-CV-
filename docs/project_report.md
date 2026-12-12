# Project report - Intelligent Traffic Monitoring System

**Author:** Pranav Ambre  **Type:** Internship project

## 1. Introduction
Traffic cameras produce footage that is hard to summarise by eye. This project analyses images, videos and live camera feeds to find
cars and people, identify car colours, and present colour-coded results and statistics in an easy GUI.

## 2. Task requirements
Predict car colour, count cars at a traffic signal, RED rectangle for blue cars, BLUE rectangles for other cars, show the number of
people, and provide a GUI with input image preview. All of these are implemented; video upload and live camera were added as extensions.

## 3. Design
Modular layers: model management, detection, colour classification, counting, drawing, analytics, tracking, GUI, export (see README architecture).
Pretrained YOLO11s handles detection (no custom training is claimed); OpenCV HSV rules handle colour; a small IoU tracker handles video/live.

## 4. Implementation highlights
* Real progress reporting for 7 pipeline stages
* Mandatory rectangle rules isolated in one module and unit-tested at pixel level
* Counting invariant enforced: total cars = blue cars + other-colour cars
* Colour agreement not presented as probability; Unknown when unreliable
* Friendly errors for invalid / corrupted / oversized files, missing weights, lost camera connections

## 5. Testing
Automated tests cover image loading, formats, colour classification, rectangle assignment, counting, analytics, CSV/JSON/PDF export,
annotated-image generation, video analysis and tracking, live-stream helpers and invalid-input handling.
They use synthetic data; real-model accuracy was not benchmarked.

## 6. Limitations and future work
See README sections 18-19.

## 7. Conclusion
The project delivers a working, documented traffic-analysis application covering the internship task and extending it to video and live feeds.
