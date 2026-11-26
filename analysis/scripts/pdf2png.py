import sys, fitz
doc = fitz.open(sys.argv[1]); pages = [int(p) for p in sys.argv[3:]] or range(len(doc))
for i in pages:
    doc[i].get_pixmap(dpi=int(110)).save(f"{sys.argv[2]}_{i+1}.png")
print(len(doc), "pages")
