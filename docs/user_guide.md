# User guide (no programming needed)

1. **Start**: double-click your terminal, activate the venv, run `streamlit run app.py`.
2. **Home page**: drag an image (JPG/PNG) or video (MP4/AVI/MOV/MKV) into the upload box. You see a preview. Wrong file? Press **Remove file** or just upload another.
3. **Sidebar settings**: *Confidence threshold* (lower = finds more, but more mistakes), *Processing quality*, switches for pedestrians and labels, *analyse every Nth frame* (video/live). **Reset settings** restores the defaults.
4. Press **Start analysis**. Each processing step is listed as it really happens.
5. **Image Analysis**: original on the left, AI result on the right. RED = blue car, BLUE = other car, GREEN = person.
6. **Vehicle Details**: table of every detection; filter by blue cars / other cars / pedestrians / colour; search an ID.
7. **Traffic Analytics**: charts and plain-language insights. **Reports & Exports**: download image, CSV, JSON, PDF.
8. **Video Analysis**: annotated video, unique cars, counts over time, tracked-object table, downloads.
9. **Live Camera**: pick webcam / IP camera address / browser snapshot, press **Start live analysis**, press **Stop** when done. Download the session log afterwards.

Tip: if a colour label looks wrong, check the lighting - the app says *Other / Unknown* when it is not sure.
