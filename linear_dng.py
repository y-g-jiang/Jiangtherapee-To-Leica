"""Decode RGB and monochrome DNG LinearRaw into the linear sRGB working space."""

import math
import tempfile

import cv2
import imagecodecs
import numpy as np
import tifffile

import capture
import sensor
import raw_profile
from raw_profile import (values, adapt, temperature, working_matrix, fixed_matrix,
                         D50, D65, XYZ_SRGB, ILLUMINANTS, BRADFORD, ISOTHERMS)


RECOVERY_CONTEXT = 256
RECOVERY_CORE = 1536
DEVELOPED_MODELS = {'JCam JTL Linear sRGB', 'JCam ToLeica 65000 Linear sRGB',
                    'Prism RAW 65000 Linear sRGB'}


def raw_page(doc):
    pending = list(doc.pages)
    if not pending or 50706 not in pending[0].tags:
        return None
    while pending:
        page = pending.pop(0)
        if page.photometric == 34892 and page.samplesperpixel in (1, 3) and not page.subfiletype & 1:
            return page
        if page.pages is not None:
            pending.extend(page.pages)
    return None


def geometry(page):
    active = values(page.tags, 50829, [0, 0, page.imagelength, page.imagewidth]).astype(int)
    top, left, bottom, right = active
    if not (0 <= top < bottom <= page.imagelength and 0 <= left < right <= page.imagewidth):
        raise ValueError('Linear DNG: invalid active area')
    origin = values(page.tags, 50719, [0, 0])
    size = values(page.tags, 50720, [right - left, bottom - top])
    x, y = np.rint(origin).astype(int)
    width, height = np.rint(size).astype(int)
    if not (0 <= x < x + width <= right - left and 0 <= y < y + height <= bottom - top):
        raise ValueError('Linear DNG: invalid default crop')
    return active, (top + y, left + x, height, width)


def normalization(page, active):
    top, left, bottom, right = active
    repeat = values(page.tags, 50713, [1, 1]).astype(int)
    black = values(page.tags, 50714, [0])
    if page.samplesperpixel == 1 and tuple(repeat) == (1,):
        # Some monochrome cameras write a scalar for the constant black level.
        repeat = (1, 1)
    if len(repeat) != 2 or min(repeat) < 1 or max(repeat) > max(page.shape[:2]):
        raise ValueError('Linear DNG: invalid black level repeat dimensions')
    channels = page.samplesperpixel
    if black.size in (1, channels):
        black = np.broadcast_to(black, (*repeat, channels))
    else:
        black = black.reshape(*repeat, channels)
    delta_x = values(page.tags, 50715, np.zeros(right - left))
    delta_y = values(page.tags, 50716, np.zeros(bottom - top))
    if len(delta_x) != right - left or len(delta_y) != bottom - top:
        raise ValueError('Linear DNG: invalid black level offsets')
    max_x = [delta_x[x::repeat[1]].max() for x in range(min(repeat[1], right - left))]
    max_y = [delta_y[y::repeat[0]].max() for y in range(min(repeat[0], bottom - top))]
    peak = (black[:len(max_y), :len(max_x)] + np.asarray(max_x)[None, :, None]
            + np.asarray(max_y)[:, None, None]).max(axis=(0, 1))
    span = values(page.tags, 50717, (1 << page.bitspersample) - 1) - peak
    if span.shape != (channels,) or np.any(span <= 0):
        raise ValueError('Linear DNG: invalid black or white level')
    table = values(page.tags, 50712)
    return black.astype('f'), delta_x.astype('f'), delta_y.astype('f'), (1 / span).astype('f'), table


def packed_rows(path, page, top, height):
    width = page.imagewidth
    channels = page.samplesperpixel
    bits = page.bitspersample
    stride = (width * channels * bits + 7) // 8
    if not 8 < bits < 16 or page.fillorder != 1:
        raise ValueError('Linear DNG: unsupported packed sample format')
    shifts = np.arange(width * channels, dtype=np.int32) * bits
    starts, shifts = shifts // 8, 24 - bits - shifts % 8
    end = top + height
    with path.open('rb') as stream:
        for index, (offset, length) in enumerate(zip(page.dataoffsets, page.databytecounts)):
            first = index * page.rowsperstrip
            last = min(first + page.rowsperstrip, page.imagelength)
            start, stop = max(top, first), min(end, last)
            if stop <= start:
                continue
            if length != (last - first) * stride:
                raise ValueError('Linear DNG: invalid packed strip length')
            stream.seek(offset + (start - first) * stride)
            for y in range(start, stop, 64):
                count = min(64, stop - y)
                data = stream.read(count * stride)
                if len(data) != count * stride:
                    raise ValueError('Linear DNG: incomplete packed strip')
                rows = np.pad(np.frombuffer(data, np.uint8).reshape(count, stride), ((0, 0), (0, 2)))
                words = rows[:, starts].astype('uint32') << 16
                words |= rows[:, starts + 1].astype('uint32') << 8
                words |= rows[:, starts + 2]
                words >>= shifts.astype('uint32')
                words &= (1 << bits) - 1
                yield y, words.astype(np.uint16).reshape(count, width, channels)


def raster_rows(path, page, top, height):
    if page.is_memmappable:
        # SubIFD indexes are relative to their parent. Use the selected IFD's byte offset.
        dtype = page.dtype.newbyteorder(page.parent.byteorder)
        shape = (page.imagelength, page.imagewidth, page.samplesperpixel)
        image = np.memmap(path, mode='r', dtype=dtype, offset=page.dataoffsets[0], shape=shape)
        try:
            for y in range(top, top + height, 64):
                yield y, image[y:min(top + height, y + 64)]
        finally:
            del image
        return
    if page.compression == 1 and page.bitspersample not in (8, 16) and not page.is_tiled:
        yield from packed_rows(path, page, top, height)
        return
    software = page.parent.pages[0].tags.get(305)
    if (page.compression == 7 and page.bitspersample == 16 and not page.is_tiled
            and page.planarconfig == 1 and page.samplesperpixel == 3
            and getattr(software, 'value', '') == 'JCam N7 V5'):
        rows = page.rowsperstrip
        with path.open('rb') as stream:
            for index in range(top // rows, (top + height - 1) // rows + 1):
                y = index * rows
                length = page.databytecounts[index]
                stream.seek(page.dataoffsets[index])
                data = stream.read(length)
                if len(data) != length:
                    raise ValueError('Linear DNG: incomplete lossless JPEG strip')
                rgb = imagecodecs.jpegsof3_decode(data)
                if rgb.dtype != np.uint16 or rgb.shape != (min(rows, page.imagelength - y), page.imagewidth, 3):
                    raise ValueError('Linear DNG: invalid lossless JPEG strip layout')
                yield y, rgb
        return
    # Use the TIFF codecs for non-contiguous strips and tiles. A tile row is the largest
    # intermediate raster. Sort by IFD index, since file offset order can differ.
    slab = None
    row = 0
    try:
        for segment, (_, _, y, x, _), _ in page.segments(maxworkers=1, sort=False):
            if segment is None:
                raise ValueError('Linear DNG: missing strip or tile')
            if slab is not None and row != y:
                yield row, slab
                slab = None
            if slab is None:
                row = y
                slab = np.empty((min(len(segment[0]), page.imagelength - y), page.imagewidth,
                                 page.samplesperpixel), segment.dtype)
            columns = min(segment.shape[2], page.imagewidth - x)
            slab[:, x:x+columns] = segment[0, :len(slab), :columns]
        if slab is not None:
            yield row, slab
    except (KeyError, NotImplementedError) as error:
        raise ValueError(f'Linear DNG: unsupported compression ({page.compression.name})') from error


def oriented(image, orientation):
    if orientation in (5, 6, 7, 8):
        image = image.swapaxes(0, 1)
    if orientation in (3, 4, 7, 8):
        image = image[::-1]
    if orientation in (2, 3, 6, 7):
        image = image[:, ::-1]
    return image


def float_raster(shape):
    if math.prod(shape) * 4 <= 48 * 1024**2:
        return np.zeros(shape, dtype='f')
    with tempfile.TemporaryFile() as store:
        return np.memmap(store, dtype='f', mode='w+', shape=shape)


def normalized_rows(path, page, rect, active, levels, cancelled):
    top, left, height, width = rect
    black, dx, dy, gain, table = levels
    x = np.arange(left, left + width) - active[1]
    black_x = black[:, x % black.shape[1]] + dx[x][None, :, None]
    filled = top
    for y, raster in raster_rows(path, page, top, height):
        start, end = max(y, top), min(y + len(raster), top + height)
        if start >= end:
            continue
        if start != filled:
            raise ValueError('Linear DNG: incomplete raster')
        for y0 in range(start, end, 64):
            if cancelled():
                raise InterruptedError('已取消')
            y1 = min(y0 + 64, end)
            rows = raster[y0-y:y1-y, left:left+width]
            if table is not None:
                rows = table[np.minimum(rows, len(table) - 1)]
            position = np.arange(y0, y1) - active[0]
            rgb = rows.astype('f')
            rgb -= black_x[position % black.shape[0]]
            rgb -= dy[position, None, None]
            rgb *= gain
            # Preserve headroom through scene reconstruction.
            yield y0, rgb, rows
        filled = end
    if filled != top + height:
        raise ValueError('Linear DNG: incomplete raster')


def recover_region(path, page, rect, bounds, active, levels, wb, cancelled, *, fixed=None):
    top, left, height, width = rect
    first, start, last, stop = bounds
    restored = float_raster((last - first, stop - start, 3))
    # Use the same neighborhood for previews and exports. Large clipped areas
    # are processed in overlapping windows to bound the native scratch space.
    certainty = np.zeros((last-first,stop-start),dtype="u1")
    for y in range(first, last, RECOVERY_CORE):
        for x in range(start, stop, RECOVERY_CORE):
            y1, x1 = min(y + RECOVERY_CORE, last), min(x + RECOVERY_CORE, stop)
            sy, sx = max(top, y - RECOVERY_CONTEXT), max(left, x - RECOVERY_CONTEXT)
            ey = min(top + height, y1 + RECOVERY_CONTEXT)
            ex = min(left + width, x1 + RECOVERY_CONTEXT)
            h, w = ey - sy, ex - sx
            patch = np.empty((max(32, h), max(32, w), 3), dtype='f')
            for offset, rgb, _ in normalized_rows(path, page, (sy, sx, h, w), active, levels, cancelled):
                patch[offset-sy:offset-sy+len(rgb), :w] = rgb * wb if fixed is None else rgb
            patch[:h, w:] = patch[:h, w-1:w]
            patch[h:] = patch[h-1:h]
            if fixed is None:
                missing = capture.reconstruct(patch, wb, capture.loss(patch/wb), cancelled)
            else:
                missing = sensor.spectral_recover(patch, np.ones(3,'f'), capture.loss(patch), fixed, cancelled)
            if missing is not None:
                certainty[y-first:y1-first,x-start:x1-start]=missing[y-sy:y1-sy,x-sx:x1-sx]
            core = patch[y-sy:y1-sy, x-sx:x1-sx]
            restored[y-first:y1-first, x-start:x1-start] = core / wb if fixed is None else core
    return restored, certainty


def render_rows(bands, output, rect, matrix, cancelled, progress=None, shade=None):
    top, _, height, width = rect
    th, tw = output.shape[:2]
    row_out = 0
    row_end = height / th
    for y, rgb in bands:
        if shade is not None:
            shade(y, rgb)
        sensor.to_working(rgb, matrix, None, cancelled, inplace=True)
        start = y - top
        if (th, tw) == (height, width):
            output[start:start+len(rgb)] = rgb
        else:
            # Integrate strips on one global area-resampling grid.
            slab = cv2.resize(rgb, (tw, len(rgb)), interpolation=cv2.INTER_AREA)
            for offset, row in enumerate(slab, start):
                if row_end <= offset + 1:
                    output[row_out] += (row_end - offset) * row
                    row_out += 1
                    old_end, row_end = row_end, (row_out + 1) * height / th
                    if row_out < th:
                        output[row_out] += (offset + 1 - old_end) * row
                else:
                    output[row_out] += row
        if progress:
            progress(start + len(rgb), height)
    if (th, tw) != (height, width):
        output *= th / height


def n7_shading(tags, shape):
    data = getattr(tags.get(50740), 'value', b'')
    marker = b'JCam\0N7Lens\x01'
    if not isinstance(data, bytes) or not data.startswith(marker):
        return {}, None
    start = len(marker)
    cfa = data[start:start+4]
    if sorted(cfa) != [0, 1, 1, 2]:
        return {}, None
    return sensor.parse_shading(data[start+4:], shape), np.frombuffer(cfa, 'u1').reshape(2, 2)


def read(path, edge, cancelled, progress=None, *, info=None, spectral=False):
    try:
        doc = tifffile.TiffFile(path)
    except tifffile.TiffFileError:
        return None
    with doc:
        page = raw_page(doc)
        if page is None:
            return None
        if page.planarconfig != 1 or page.dtype is None or page.dtype.kind != 'u' or not 8 <= page.bitspersample <= 16:
            return None
        tags = {**{t.code: t for t in doc.pages[0].tags.values()}, **{t.code: t for t in page.tags.values()}}
        orientation = int(values(tags, 274, 1)[0])
        active, rect = geometry(page)
        top, left, height, width = rect
        levels = normalization(page, active)
        scale = min(1., edge / max(width, height)) if edge else 1.
        tw, th = max(1, round(width * scale)), max(1, round(height * scale))
        output = float_raster((th, tw, 3))

        def source():
            return normalized_rows(path, page, rect, active, levels, cancelled)

        if page.samplesperpixel == 1:
            # A monochrome sensor has no channel balance or missing color to recover.
            baseline = float(values(tags, 50730, 0)[0])
            if not -127 < baseline < 127:
                raise ValueError('Linear DNG: invalid monochrome exposure calibration')
            gain = np.float32(2 ** baseline)
            bands = ((y, np.repeat(gray * gain, 3, axis=2)) for y, gray, _ in source())
            render_rows(bands, output, rect, np.eye(3, dtype=np.float32), cancelled, progress)
            if info is not None:
                info['monochrome'] = True
            return oriented(output, orientation), max(width, height)

        developed = getattr(tags.get(50708), 'value', None) in DEVELOPED_MODELS
        if not developed:
            profile = raw_profile.resolve(path, path, doc.pages[0], page)
            if info is not None:
                info.update(matrix_source=profile.source, matrix_detail=profile.detail)
            color_tags = profile.tags
        else:
            color_tags = tags
        if spectral:
            matrix = fixed_matrix(color_tags)
            wb = None
        else:
            matrix, wb = working_matrix(color_tags)
        if developed:
            if info is not None:
                info['developed'] = True
            render_rows(((y, rgb) for y, rgb, _ in source()), output, rect, matrix, cancelled, progress)
            return oriented(output, orientation), max(width, height)

        maps, cfa = n7_shading(tags, page.shape[:2])
        shade = None
        if maps:
            columns = sensor.shading_columns(maps, cfa, page.imagewidth, left, width)

            def shade(y, rgb):
                sensor.shade_rows(rgb, columns, page.imagelength, y, cancelled)

        # Use measured codes for support. Camera WB and scene EV are separate.
        white = values(page.tags, 50717, (1 << page.bitspersample) - 1)
        shoulder = np.ceil(white - .03 / levels[3])
        first, start, last, stop = top + height, left + width, top, left
        clipped = False

        def bands():
            nonlocal first, start, last, stop, clipped
            for y, rgb, rows in source():
                near = ((rows[..., 0] >= shoulder[0]) | (rows[..., 1] >= shoulder[1])
                        | (rows[..., 2] >= shoulder[2]))
                if near.any():
                    clipped = True
                    ys = np.flatnonzero(near.any(axis=1))
                    xs = np.flatnonzero(near.any(axis=0))
                    first, last = min(first, y + ys[0]), max(last, y + ys[-1] + 1)
                    start, stop = min(start, left + xs[0]), max(stop, left + xs[-1] + 1)
                yield y, rgb

        render_rows(bands(), output, rect, matrix, cancelled, progress, shade)
        if clipped:
            restored, uncertainty = recover_region(path, page, rect, (first, start, last, stop), active, levels, wb, cancelled,
                                                    fixed=matrix if spectral else None)
            if info is not None and uncertainty.any():
                mask = np.zeros((height,width),dtype="u1")
                mask[first-top:last-top,start-left:stop-left] = uncertainty
                info['clipping'] = np.ascontiguousarray(oriented(mask,orientation))
            if (th, tw) == (height, width):
                if maps:
                    sensor.apply_shading(restored, maps, cfa, page.shape[:2], start, first, cancelled)
                sensor.to_working(restored, matrix, None, cancelled, inplace=True)
                output[first-top:last-top, start-left:stop-left] = restored
                return oriented(output, orientation), max(width, height)

            def corrected():
                for y, rgb, _ in source():
                    a, b = max(y, first), min(y + len(rgb), last)
                    if a < b:
                        rgb[a-y:b-y, start-left:stop-left] = restored[a-first:b-first]
                    yield y, rgb

            output.fill(0)
            render_rows(corrected(), output, rect, matrix, cancelled, shade=shade)
        return oriented(output, orientation), max(width, height)
