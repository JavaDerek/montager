from montager.prep import phash_groups, square_crop


def test_square_crop_contains_faces_and_stays_inside():
    boxes = [[400, 300, 100, 120], [600, 320, 90, 110]]
    x, y, side = square_crop(1600, 1200, boxes, margin=0.5)
    assert 0 <= x and 0 <= y and x + side <= 1600 and y + side <= 1200
    for bx, by, bw, bh in boxes:
        assert x <= bx and y <= by and bx + bw <= x + side and by + bh <= y + side


def test_square_crop_minimum_context():
    x, y, side = square_crop(4000, 3000, [[2000, 1000, 100, 100]], margin=0.5)
    assert side >= 240  # at least 2.4x the face height


def test_square_crop_clamps_at_edge():
    x, y, side = square_crop(1000, 800, [[0, 0, 100, 100]], margin=0.5)
    assert x == 0 and y == 0


def test_square_crop_returns_none_when_faces_too_far_apart():
    assert square_crop(2000, 500, [[10, 100, 100, 100], [1800, 100, 100, 100]], margin=0.5) is None


def test_phash_groups():
    a = 0x0F0F0F0F0F0F0F0F
    b = a ^ 0b111          # 3 bits away
    c = ~a & (2**64 - 1)   # far away
    groups = sorted(sorted(g) for g in phash_groups([a, b, c], max_dist=6))
    assert groups == [[0, 1], [2]]


def test_group_faces_pairs_neighbours_of_different_people():
    from montager.pages import group_faces
    faces = [("A", [100, 100, 50, 60]), ("B", [170, 105, 48, 58]),   # same print, side by side
             ("A", [900, 100, 50, 60]),                                # another print
             ("B", [100, 900, 50, 60]), ("B", [170, 900, 50, 60])]     # two of B: never paired together
    groups = sorted(sorted(g) for g in group_faces(faces))
    assert [0, 1] in groups
    assert [2] in groups and [3] in groups and [4] in groups


def test_group_faces_ignores_differently_sized_neighbours():
    from montager.pages import group_faces
    faces = [("A", [100, 100, 40, 40]), ("B", [150, 100, 100, 100])]
    assert sorted(sorted(g) for g in group_faces(faces)) == [[0], [1]]
