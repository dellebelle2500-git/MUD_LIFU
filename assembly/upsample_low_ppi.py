"""Raise embedded data images below 300 ppi (voxel maps and colour bar of Fig 4e, ROI heatmap and colour bar of Supplementary Fig 6d: one image pixel per voxel, cell or colour step)
to >= 600 ppi by integer nearest-neighbour repetition, so the picture is unchanged and preflight sees >= 300 ppi. Alpha (SMask) kept.
    python assembly/upsample_low_ppi.py out/main/Fig4.pdf ..."""
import sys, math, pymupdf as m
for f in sys.argv[1:]:
    doc = m.open(f); pg = doc[0]; done = 0
    for info in pg.get_image_info(xrefs=True):
        x = info['xref']; bb = m.Rect(info['bbox'])
        if not x or bb.width < 1: continue
        ppi = info['width'] / (bb.width / 72)
        if ppi >= 299: continue
        k = math.ceil(600 / ppi)
        pix = m.Pixmap(doc, x)
        smask = doc.xref_get_key(x, 'SMask')
        if smask[0] == 'xref':
            pix = m.Pixmap(pix, m.Pixmap(doc, int(smask[1].split()[0])))
        if pix.colorspace and pix.colorspace.n not in (1, 3): pix = m.Pixmap(m.csRGB, pix)
        from PIL import Image
        im = Image.frombytes('RGBA' if pix.alpha and pix.n == 4 else ('LA' if pix.alpha else ('L' if pix.n == 1 else 'RGB')), (pix.width, pix.height), pix.samples)
        im = im.resize((pix.width * k, pix.height * k), Image.NEAREST)
        import io; b = io.BytesIO(); im.save(b, 'PNG')
        pg.replace_image(x, stream=b.getvalue()); done += 1
        print(f'{f}: image {x} {info["width"]}x{info["height"]} at {ppi:.0f} ppi -> x{k}')
    doc.save(f + '.tmp', garbage=3, deflate=True); doc.close()
    import os; os.replace(f + '.tmp', f)
