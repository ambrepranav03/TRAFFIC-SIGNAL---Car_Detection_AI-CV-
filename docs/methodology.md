# Technical methodology

## Pipeline (image)
Load (validate type/size/pixels, EXIF rotation, RGB->BGR) -> init model -> YOLO11 inference (classes car, motorcycle, bus, truck, person)
-> confidence filter -> duplicate suppression -> minimum box size -> IDs -> per-car colour -> rectangle rules -> drawing -> analytics.

## Detection
YOLO11s, COCO-pretrained. Inference size 640 / 960 / 1280 px by quality preset. NMS IoU 0.5 in the model, then a second pass
(same class IoU >= 0.6; cross-vehicle IoU >= 0.85; people are never suppressed by vehicles).
Counted as cars: COCO class `car` only. Buses, trucks and motorcycles are reported separately.

## Colour classification (core/colour_classifier.py)
1. Body ROI: rows 38-90 % and columns 10-90 % of the box (drops windows, under-car shadow, side background).
2. Downscale to <= 96 px, 3x3 median blur.
3. Ignore specular glints (V >= 245, S < 30) unless they cover >= 70 % of the region (white car).
4. HSV rules (OpenCV H 0-179): V < 55 black; S < 60: V < 125 grey, < 185 silver, else white; S >= 60: red H <= 7 or >= 165;
   orange 8-19 (V >= 140) else brown; yellow 20-35 (V >= 120) else brown; green 36-84; blue 90-135; other hues -> Unknown.
5. Majority vote. Unknown if the winner has < 30 % of pixels or too few pixels exist.
Reported "pixel agreement" = winner share. It is a heuristic ratio, not a calibrated probability, and is hidden when the colour is Unknown.
Known weaknesses: white/silver/grey boundaries depend on exposure; night images; coloured lighting; busy backgrounds in the box.
No machine-learning model is used for colour, and none is claimed.

## Rectangle rules (core/box_rules.py)
Blue -> RED, all other cars -> BLUE, person -> GREEN, other vehicles -> GREY. Drawn in OpenCV BGR: RED (0,0,255), BLUE (255,0,0), GREEN (0,200,0).

## Video and live
Frames are analysed every Nth frame. Detections are linked across processed frames by a greedy IoU tracker (IoU >= 0.30, up to 8
missed frames, confirmed after 2 hits). A car's colour = majority vote over its frames, so labels do not flicker. "Unique cars" =
confirmed car tracks. Frames larger than 1280 px (video) / 960 px (live) are scaled down. Live streams are read with OpenCV
(webcam index, or rtsp/http URL); skipped frames are only grabbed to keep latency low; the loop stops on Stop, time limit, or lost connection.

## Evaluation honesty
Automated tests verify logic on synthetic data. Real-world accuracy (detection and colour) has to be measured on labelled traffic images;
this project ships no such benchmark. Suggested approach: label ~100 cars, compare predicted vs true colour, report per-colour accuracy.
