import struct
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import imagecodecs
import numpy as np
import tifffile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import linear_dng


def private_gain_map(shape):
    data = bytearray(b'JCam\0N7Lens\x01\x00\x01\x01\x02')
    data += struct.pack('>I', 4)
    for (row, col), gain in zip(np.ndindex(2, 2), (1.25, 1.5, 2.5, 1.75)):
        block = struct.pack('>10I4dIf', row, col, *shape, 0, 1, 2, 2, 1, 1, 1., 1., 0., 0., 1, gain)
        data += struct.pack('>4I', 9, 0, 0, len(block)) + block
    return bytes(data)


def write_dng(path, image, *, lens=b'', compressed=False):
    matrix = np.rint(linear_dng.XYZ_SRGB * 1000000).astype(int).ravel()
    rationals = tuple(entry for value in matrix for entry in (int(value), 1000000))
    tags = [(50706, 'B', 4, (1, 4, 0, 0), False),
            (50714, 'H', 3, (8192,) * 3, False),
            (50717, 'H', 3, (65535,) * 3, False),
            (50721, '2i', 9, rationals, False),
            (50728, '2I', 3, (1, 1) * 3, False),
            (50730, '2i', 1, (1, 1), False)]
    if lens:
        tags.append((50740, 'B', len(lens), lens, False))
    with tifffile.TiffWriter(path) as writer:
        writer.write(np.zeros((8, 8, 3), 'u1'), photometric='rgb', subfiletype=1,
                     subifds=1, software='JCam N7 V5', metadata=None, extratags=tags)
        raw = image
        if compressed:
            raw = (imagecodecs.jpeg_encode(image[y:y+16], lossless=True, bitspersample=16,
                                          colorspace='RGB', outcolorspace='RGB')
                   for y in range(0, len(image), 16))
        writer.write(raw, shape=image.shape, dtype=image.dtype, rowsperstrip=16,
                     photometric=34892, compression=7 if compressed else 1,
                     metadata=None, extratags=tags[1:3])


class LinearDng(unittest.TestCase):
    def test_no_capture_white_needed(self):
        codes=np.random.default_rng(35).integers(8400,62000,(32,44,3),dtype='u2')
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/'linear.dng'
            write_dng(path,codes)
            a=linear_dng.read(path,None,lambda:False,spectral=True)[0]
            with tifffile.TiffFile(path,mode='r+') as doc:
                tag=doc.pages[0].tags[50728]
                tag.overwrite((1,8,1,1,10,1))
            b=linear_dng.read(path,None,lambda:False,spectral=True)[0]
            np.testing.assert_array_equal(a,b)
            with tifffile.TiffFile(path) as doc:
                tags=dict(doc.pages[0].tags.items())
                del tags[50728]
                self.assertTrue(np.isfinite(linear_dng.fixed_matrix(tags)).all())

    def test_monochrome_lossless_subifd_preserves_levels_crop_and_orientation(self):
        codes = np.arange(280, dtype=np.uint16).reshape(14, 20) * 5 + 64
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'mono.dng'
            tags = [(274, 'H', 1, 6, False),
                    (50706, 'B', 4, (1, 2, 0, 0), False),
                    (50730, '2i', 1, (1, 1), False)]
            active = [(50713, 'H', 1, 1, False),
                      (50714, 'I', 1, 64, False),
                      (50717, 'I', 1, 2480, False),
                      (50719, 'I', 2, (2, 1), False),
                      (50720, 'I', 2, (16, 10), False),
                      (50829, 'I', 4, (1, 0, 13, 20), False)]
            with tifffile.TiffWriter(path) as writer:
                writer.write(np.zeros((8, 8, 3), 'u1'), photometric='rgb', subfiletype=1,
                             subifds=1, metadata=None, extratags=tags)
                payload = imagecodecs.jpeg_encode(codes, lossless=True, bitspersample=16)
                writer.write(iter((payload,)), shape=codes.shape, dtype=codes.dtype, rowsperstrip=14,
                             photometric='minisblack', compression=7, metadata=None, extratags=active)
            # tifffile's writer requires three samples for LinearRaw. Change
            # the SubIFD's photometric tag to describe the monochrome DNG.
            with tifffile.TiffFile(path, mode='r+') as doc:
                doc.pages[0].pages[0].tags[262].overwrite(34892)
            info = {}
            full, edge = linear_dng.read(path, None, lambda: False, info=info)
            preview, _ = linear_dng.read(path, 8, lambda: False)
            gray = np.rot90((codes[2:12, 2:18].astype(np.float32)-64) * (2 / (2480-64)), -1)
            expected = np.repeat(gray[..., None], 3, axis=2)
            self.assertEqual(edge, 16)
            self.assertEqual(info, {'monochrome': True})
            np.testing.assert_allclose(full, expected, atol=2e-7)
            np.testing.assert_allclose(preview, cv2.resize(expected, (5, 8), interpolation=cv2.INTER_AREA), atol=2e-7)

    def test_n7_strips_and_highlight_order_match_at_preview_and_export_size(self):
        shape = (64, 96)
        codes = np.full((*shape, 3), (17000, 15000, 12000), dtype='u2')
        codes[20:42, 32:64] = (60000, 65535, 65535)
        with tempfile.TemporaryDirectory() as folder:
            plain, shaded = (Path(folder) / (stem + '.dng') for stem in ('plain', 'shaded'))
            write_dng(plain, codes)
            write_dng(shaded, codes, lens=private_gain_map(shape), compressed=True)
            base, _ = linear_dng.read(plain, None, lambda: False)
            full, edge = linear_dng.read(shaded, None, lambda: False)
            preview, _ = linear_dng.read(shaded, 48, lambda: False)
            self.assertEqual(edge, 96)
            np.testing.assert_allclose(base[0, 0], 2 * (codes[0, 0].astype(float) - 8192) / (65535 - 8192), atol=2e-6)
            np.testing.assert_allclose(full, base * [1.25, 2., 1.75], atol=3e-6)
            np.testing.assert_allclose(preview, cv2.resize(full, (48, 32), interpolation=cv2.INTER_AREA), atol=2e-6)


if __name__ == '__main__':
    unittest.main()
