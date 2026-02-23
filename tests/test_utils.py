from album_ocr.utils import generate_album_slug


def test_slug_generation():
    assert generate_album_slug("1931-1939 courting & marriage") == "1931-1939-courting--marriage"
    assert generate_album_slug("Louise's trip") == "louises-trip"
