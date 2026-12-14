"""List the sentences Turnitin highlighted as AI in a downloaded "AI Writing Report" PDF.

Usage:  python turnitin_flagged.py "Phase 1-5.pdf" [out.md]

Highlights in these PDFs are raster pictures (light cyan, about RGB 186,232,240), so the script
renders each page, checks the background colour behind every word, and joins neighbouring
highlighted words into passages. It prints the flagged passages by page, the flagged word count
and the score printed on page 2. Flagged words / score gives the size of the scored text, which
lets you estimate how many words must stop being flagged to get under 20%.
Only highlights are read; it cannot tell you WHY a sentence was flagged.
"""
import re, sys, fitz

S = 3  # render scale

def kind(px):
    r, g, b = px
    if b - r > 25 and g > 200 and r < 235: return 'c'      # highlight
    if r > 245 and g > 245 and b > 245: return 'w'          # white page
    return 'd'                                              # text pixel

def flagged_runs(pdf):
    d = fitz.open(pdf); runs = []
    for pi in range(2, len(d)):
        p = d[pi]; pix = p.get_pixmap(matrix=fitz.Matrix(S, S))
        words = [w for w in p.get_text('words') if w[1] > 45 and w[3] < 790]   # skip header/footer
        words.sort(key=lambda w: (w[5], w[6], w[7])); flags = []
        for w in words:
            c = wh = 0
            for xi in range(int(w[0]*S), int(w[2]*S)+1, 2):
                for yi in range(int(w[1]*S), int(w[3]*S)+1, 2):
                    if 0 <= xi < pix.width and 0 <= yi < pix.height:
                        k = kind(pix.pixel(xi, yi)); c += k == 'c'; wh += k == 'w'
            flags.append((w[4], c > wh and c > 0))
        cur = []
        for i, (t, f) in enumerate(flags):
            if f: cur.append(t); continue
            nxt = flags[i+1][1] if i+1 < len(flags) else False
            if cur and nxt: cur.append(t)           # bridge a single unflagged word
            elif cur: runs.append((pi+1, ' '.join(cur))); cur = []
        if cur: runs.append((pi+1, ' '.join(cur)))
    return d, [r for r in runs if len(r[1].split()) >= 6]

if __name__ == '__main__':
    pdf = sys.argv[1]; out = sys.argv[2] if len(sys.argv) > 2 else None
    d, runs = flagged_runs(pdf)
    head = d[1].get_text()
    score = re.search(r'(\*|\d+)%\s+detected as AI', head)
    n = sum(len(t.split()) for _, t in runs)
    lines = [f'# Flagged passages in {pdf}', f'Score on page 2: {score.group(0) if score else "not found"}',
             f'Flagged words found: {n} in {len(runs)} passages', '']
    if score and score.group(1).isdigit() and int(score.group(1)) > 0:
        lines.append(f'Scored text is about {round(n/int(score.group(1))*100)} words; 20% of that is about {round(n/int(score.group(1))*20)} flagged words.')
        lines.append('')
    for pg, t in sorted(runs, key=lambda r: -len(r[1].split())):
        lines.append(f'- p.{pg} ({len(t.split())} words): {t}')
    text = '\n'.join(lines)
    if out: open(out, 'w', encoding='utf-8').write(text); print('wrote', out)
    else: sys.stdout.reconfigure(encoding='utf-8'); print(text[:3000])
