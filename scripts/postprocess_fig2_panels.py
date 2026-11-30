"""Crops of four Fig. 2 panel PDFs after the panel scripts have run. Every edit removes an empty horizontal band or crops an
empty margin; no mark, text or data point moves relative to its axes.
  Fig2a_heatmaps_v6     -> Fig2a_heatmaps_v7     colour bar moved up (band 258-275 pt removed)
  Fig2b_brain3d_v6      -> Fig2b_brain3d_v6c     empty bottom margin cropped
  Fig2c_strength_ec_v7  -> Fig2c_strength_ec_v8  empty plot area above the x axis shortened (band 257.5-267.5 pt), top margin 7 pt
  Fig2d_circos_nac_v2   -> Fig2d_circos_nac_v3   legend moved up (band 268-285 pt removed)
    python scripts/postprocess_fig2_panels.py figs figs"""
import os, sys, pymupdf as m
SRC, OUT = sys.argv[1], sys.argv[2]

def cut(name_in, name_out, bands=(), top=0.0, bottom=None):
    """remove horizontal bands [a, b] (pt from top), crop `top` pt at the top and crop the page at `bottom` pt (original coordinates)."""
    if not os.path.exists(f'{SRC}/{name_in}.pdf'):
        print(f'{name_out}: skipped, {name_in}.pdf not found'); return
    src = m.open(f'{SRC}/{name_in}.pdf'); W, H = src[0].rect.width, src[0].rect.height
    bottom = H if bottom is None else bottom
    keep, y = [], top
    for a, b in sorted(bands):
        keep.append((y, a)); y = b
    keep.append((y, bottom))
    newH = sum(b - a for a, b in keep)
    doc = m.open(); pg = doc.new_page(width=W, height=newH); y0 = 0.0
    for a, b in keep:
        pg.show_pdf_page(m.Rect(0, y0, W, y0 + b - a), src, 0, clip=m.Rect(0, a, W, b)); y0 += b - a
    doc.save(f'{OUT}/{name_out}.pdf', garbage=3, deflate=True)
    print(f'{name_out}: {H/72*25.4:.1f} -> {newH/72*25.4:.1f} mm')

cut('Fig2a_heatmaps_v6', 'Fig2a_heatmaps_v7', bands=[(258.0, 275.0)])
cut('Fig2b_brain3d_v6', 'Fig2b_brain3d_v6c', bottom=297.6378 - 17.0)
cut('Fig2c_strength_ec_v7', 'Fig2c_strength_ec_v8', bands=[(257.5, 267.5)], top=7.0)
cut('Fig2d_circos_nac_v2', 'Fig2d_circos_nac_v3', bands=[(268.0, 285.0)])

# Supplementary Fig 6c: replace one title (5.5 pt Liberation Sans, the font of the panel)
