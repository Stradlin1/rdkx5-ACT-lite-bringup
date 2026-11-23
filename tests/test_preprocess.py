import io
import numpy as np
from PIL import Image
from x5_act.preprocess import rgb_square, image_to_normalized_nchw
from x5_act.rosbag_to_staging import decode_ros_image
from types import SimpleNamespace


def test_letterbox_preserves_aspect():
    im = Image.new('RGB', (400, 200), (255, 0, 0))
    out = np.asarray(rgb_square(im, 224))
    assert out.shape == (224,224,3)
    assert np.all(out[0] == 0)
    assert tuple(out[112,112]) == (255,0,0)
    assert np.all(out[-1] == 0)


def test_rgb_normalization():
    out = image_to_normalized_nchw(Image.new('RGB',(224,224),(255,255,255)))
    assert out.shape == (1,3,224,224)
    np.testing.assert_allclose(out[0,:,0,0], [(1-.485)/.229, (1-.456)/.224, (1-.406)/.225], rtol=1e-5)


def test_compressed_image_decode():
    buff = io.BytesIO()
    Image.new('RGB',(20,10),(200,10,10)).save(buff,format='PNG')
    msg = SimpleNamespace(data=buff.getvalue())
    assert decode_ros_image(msg,'sensor_msgs/msg/CompressedImage').size == (20,10)


def test_bgr_stride_decode():
    pix = bytes([0,0,255, 42,42,42, 77,77])
    msg = SimpleNamespace(encoding='bgr8',height=1,width=2,step=8,data=pix)
    result = np.asarray(decode_ros_image(msg,'sensor_msgs/msg/Image'))
    assert tuple(result[0,0]) == (255,0,0)
    assert tuple(result[0,1]) == (42,42,42)
