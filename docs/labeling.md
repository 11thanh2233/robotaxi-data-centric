# Labeling guide (team convention)

The official guide on the competition website wins over this file. Update this file when the website changes.
Conventions below were read from the organisers' sample labels (`data/sample/`).

| Id | Class | What the mask covers |
|---|---|---|
| 0 | Car | whole car body, wheels included |
| 1 | Bus | whole bus / coach |
| 2 | Truck | whole visible truck; sample_03 includes the blue cabin and gray cargo box. Trailer conventions still require organiser confirmation |
| 3 | Other vehicle | cyclo, ba gác, xe lôi, tuk-tuk, three-wheelers, carts, construction vehicles |
| 4 | Motorcycle | motorbike with NO person on it (parked) |
| 5 | Motorcyclist | ONE mask: motorbike + every person riding it + cargo carried on it |
| 6 | Bicycle | bicycle with NO person on it |
| 7 | Cyclist | ONE mask: bicycle + rider(s) |
| 8 | Pedestrian | person walking or standing, not on a two-wheeler |
| 9 | Sign | sign face only, pole excluded |
| 10 | Traffic light | light housing only, pole excluded |

## Rules

- One polygon per object. No holes. If an occluder splits the object, label every visible part; the export
  joins them (or join with a thin bridge in CVAT).
- Draw tight edges: start from SAM, then fix the edge by hand. IoU is scored up to 0.95.
- Use 64 foreground pixels at long-edge 640 as an internal QC reference, pending organiser confirmation.
  Measure the rasterized visible mask with aspect ratio preserved. Do not automatically delete smaller masks.
- Do not leave a large object unlabeled "because it is hard": a correct prediction on it becomes a false positive.
- Background images (no objects, empty label file) are allowed and useful.
- Two-person review for pairs that get confused: Motorcycle vs Motorcyclist, Bicycle vs Cyclist, Truck vs Other vehicle.
