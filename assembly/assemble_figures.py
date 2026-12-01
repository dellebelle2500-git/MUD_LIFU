"""Vector figure files from a deck layout (2026-11-28). One PDF per figure, every panel placed as its own vector panel PDF
(pdf/ of the panel set) at the layout position and size, panel letters and Fig 1a boxes/arrows drawn as vector text and lines.
The page is cropped to the figure's outline (all panels, letters and shapes), so the PDF size is the print size.
Text: Liberation Sans (metric-compatible with Arial; the panels already use it). Letters bold at the layout's letter_pt.
    python assembly/assemble_figures.py assembly/layout_main.json figs out/main Fig
    python assembly/assemble_figures.py assembly/layout_supp.json figs out/supp SuppFig"""
import sys, json, os, math, pymupdf as m
LAY, PDF, OUT, STEM = sys.argv[1:5]; os.makedirs(OUT, exist_ok=True)
L = json.load(open(LAY)); MM = 72 / 25.4
REG = '/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf'; BOLD = '/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf'
fR, fB = m.Font(fontfile=REG), m.Font(fontfile=BOLD); ASC = fB.ascender
GREY = (0x7F / 255,) * 3
book = m.open()
for k, items in enumerate(L['slides'], 1):
    xs, ys = [], []
    for it in items:
        t = it.get('type')
        if t == 'arrow': xs += [it['x1'], it['x2']]; ys += [it['y1'], it['y2']]
        elif t == 'box' or not t: xs += [it['x'], it['x'] + it['w']]; ys += [it['y'], it['y'] + it['h']]
        if 'lx' in it:   # letter: glyph box (cap height), not the PowerPoint text box
            xs.append(it['lx']); ys.append(it['ly'])
    x0, y0 = min(xs), min(ys); x1, y1 = max(xs), max(ys)
    W, H = (x1 - x0) * MM, (y1 - y0) * MM
    P = lambda x, y: m.Point((x - x0) * MM, (y - y0) * MM)
    doc = m.open(); pg = doc.new_page(width=W, height=H)
    for it in items:
        if it.get('type') or 'name' not in it: continue
        src = m.open(f"{PDF}/{it['name']}.pdf")
        r = src[0].rect; assert abs(r.width / MM - it['w']) < 0.15 and abs(r.height / MM - it['h']) < 0.15, (it['name'], r.width / MM, r.height / MM, it['w'], it['h'])
        pg.show_pdf_page(m.Rect(P(it['x'], it['y']), P(it['x'] + it['w'], it['y'] + it['h'])), src, 0, keep_proportion=False)
    tw = m.TextWriter(pg.rect)
    for it in items:
        if it.get('type') == 'box':
            rr = m.Rect(P(it['x'], it['y']), P(it['x'] + it['w'], it['y'] + it['h']))
            sh = pg.new_shape(); sh.draw_rect(rr, radius=0.16667)   # corner radius = 1/6 of the shorter side, as in build_deck.js
            sh.finish(color=GREY, width=0.5, fill=None); sh.commit()
            pt = it.get('pt', 5); lh = pt * 1.2; n = len(it['lines']); ytop = rr.y0 + (rr.height - n * lh) / 2
            for j, line in enumerate(it['lines']):
                f = fB if j == 0 else fR; w = f.text_length(line, pt)
                tw.append(m.Point(rr.x0 + (rr.width - w) / 2, ytop + j * lh + pt * (1.2 - 1) / 2 + f.ascender * pt), line, font=f, fontsize=pt)
        elif it.get('type') == 'arrow':
            a, b = P(it['x1'], it['y1']), P(it['x2'], it['y2']); L_ = math.hypot(b.x - a.x, b.y - a.y); ux, uy = (b.x - a.x) / L_, (b.y - a.y) / L_
            hl, hw = 0.5 * 3 * 1.6, 0.5 * 3 * 1.6 / 2          # PowerPoint 'triangle' end, medium size, for a 0.5 pt line
            base = m.Point(b.x - ux * hl, b.y - uy * hl)
            sh = pg.new_shape(); sh.draw_line(a, base); sh.finish(color=GREY, width=0.5)
            sh.draw_polyline([m.Point(base.x - uy * hw, base.y + ux * hw), b, m.Point(base.x + uy * hw, base.y - ux * hw)]); sh.finish(color=GREY, fill=GREY, width=0, closePath=True); sh.commit()
    lp = L.get('letter_pt', 8)
    for it in items:
        if it.get('letter') and 'lx' in it:
            tw.append(P(it['lx'], it['ly']) + (0, ASC * lp), it['letter'], font=fB, fontsize=lp)
    tw.write_text(pg)
    doc.subset_fonts(); out = f'{OUT}/{STEM}{k}.pdf'; doc.save(out, garbage=3, deflate=True)
    book.insert_pdf(doc); print(f'{out}: {W/MM:.1f} x {H/MM:.1f} mm')
book.save(f'{OUT}/{STEM}_all.pdf', garbage=3, deflate=True)
