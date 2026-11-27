import numpy as np

from robotaxi_data.classes import CLASS_ID
from robotaxi_data.merge_riders import merge_riders
from robotaxi_data.yolo_seg import Instance, join_polygons, mask_to_polygon, polygon_area, rasterize

W = H = 200


def rect(x0, y0, x1, y1):
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float64)


def test_rider_merged_into_one_motorcyclist_mask():
    bike = Instance(CLASS_ID["Motorcycle"], rect(50, 100, 150, 150))
    rider = rect(80, 40, 120, 110)  # sits on the bike
    out = merge_riders([rider], [bike], W, H)
    assert [i.cls for i in out] == [CLASS_ID["Motorcyclist"]]
    union = rasterize([bike.poly, rider], W, H).sum()
    got = rasterize([out[0].poly], W, H).sum()
    assert abs(int(got) - int(union)) / union < 0.03


def test_two_people_on_one_bike_and_one_pedestrian():
    bike = Instance(CLASS_ID["Motorcycle"], rect(50, 100, 150, 150))
    riders = [rect(60, 40, 95, 110), rect(105, 40, 140, 110)]
    walker = rect(170, 60, 190, 150)  # beside, not on the bike
    out = merge_riders([*riders, walker], [bike], W, H)
    assert sorted(i.cls for i in out) == sorted([CLASS_ID["Motorcyclist"], CLASS_ID["Pedestrian"]])


def test_parked_bicycle_stays_bicycle():
    bike = Instance(CLASS_ID["Bicycle"], rect(10, 120, 60, 160))
    out = merge_riders([rect(150, 20, 170, 100)], [bike], W, H)
    assert sorted(i.cls for i in out) == sorted([CLASS_ID["Bicycle"], CLASS_ID["Pedestrian"]])


def test_join_polygons_covers_every_part():
    a, b = rect(10, 10, 50, 50), rect(100, 100, 140, 140)
    joined = join_polygons([a, b])
    filled = rasterize([joined], W, H).sum()
    expected = rasterize([a, b], W, H).sum()
    assert abs(int(filled) - int(expected)) / expected < 0.03
    assert polygon_area(a) == 1600


def test_mask_polygon_round_trip_is_exact():
    yy, xx = np.mgrid[:H, :W]
    mask = (((xx - 80) ** 2 + (yy - 90) ** 2) < 40 ** 2) | ((xx > 130) & (xx < 180) & (yy > 20) & (yy < 60))
    mask = mask.astype(np.uint8)
    back = rasterize([mask_to_polygon(mask, epsilon_px=0)], W, H)
    assert (back & mask).sum() / (back | mask).sum() > 0.995
