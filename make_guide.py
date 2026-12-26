"""make_guide.py - builds the simple-English PDF guide.  Run: python make_guide.py <picture_folder> <out.pdf>"""
import sys
from PIL import Image
from reportlab.lib.colors import HexColor, white
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph

PICS, OUT = sys.argv[1], sys.argv[2]
for n, f in (("R", "segoeui.ttf"), ("B", "segoeuib.ttf")):
    pdfmetrics.registerFont(TTFont(n, "C:/Windows/Fonts/" + f))
pdfmetrics.registerFontFamily("R", normal="R", bold="B", italic="R", boldItalic="B")
W, H = A4
M = 46
INK, GREY, LINE, SOFT = map(HexColor, ("#1b2430", "#5b6675", "#d5dbe3", "#f3f6f9"))
GREEN, RED, BLUE, ACC = map(HexColor, ("#17914a", "#d3222a", "#1f5fe0", "#0f6e84"))
c = canvas.Canvas(OUT, pagesize=A4)
c.setTitle("How our robot picks and sorts parts"); c.setAuthor("POSECRAFT"); c.setSubject("A simple guide")
page = [0]


def para(t, x, y, w, size=12, color=INK, lead=1.42):
    """Text block with its top at y; returns the y below it."""
    p = Paragraph(t, ParagraphStyle("p", fontName="R", fontSize=size, leading=size * lead, textColor=color))
    _, h = p.wrap(w, 900); p.drawOn(c, x, y - h)
    return y - h


def head(t, intro=None):
    c.setFont("B", 23); c.setFillColor(INK); c.drawString(M, H - 70, t)
    return para(intro, M, H - 84, W - 2 * M, 12.5, GREY) - 16 if intro else H - 96


def foot():
    page[0] += 1
    c.setFont("R", 9); c.setFillColor(GREY)
    c.drawString(M, 26, "How our robot picks and sorts parts"); c.drawRightString(W - M, 26, str(page[0])); c.showPage()


def pic(name, x, top, w, h, crop=None):
    """Picture filling the box w x h (cut to fit, never stretched)."""
    im = Image.open(f"{PICS}/{name}.png").convert("RGB")
    if crop: im = im.crop(crop)
    iw, ih = im.size; k = w / h
    if iw / ih > k: n = ih * k; im = im.crop((int((iw - n) / 2), 0, int((iw + n) / 2), ih))
    else: n = iw / k; im = im.crop((0, int((ih - n) / 2), iw, int((ih + n) / 2)))
    im.thumbnail((int(w * 3), int(h * 3)))
    c.saveState(); p = c.beginPath(); p.roundRect(x, top - h, w, h, 7); c.clipPath(p, stroke=0)
    c.drawImage(ImageReader(im), x, top - h, w, h); c.restoreState()


def tag(t, x, y, px=None, py=None, color=INK, size=10):
    """Small label centred at x, y, with an optional line to a point."""
    w = c.stringWidth(t, "B", size) + 12
    if px is not None:
        c.setStrokeColor(white); c.setLineWidth(1.3); c.line(x, y, px, py)
        c.setFillColor(white); c.circle(px, py, 2.4, stroke=0, fill=1)
    c.setFillColor(color); c.roundRect(x - w / 2, y - 8, w, 17, 4, stroke=0, fill=1)
    c.setFillColor(white); c.setFont("B", size); c.drawCentredString(x, y - 3.3, t)


def box(x, top, w, h, fill=SOFT):
    c.setFillColor(fill); c.roundRect(x, top - h, w, h, 8, stroke=0, fill=1)


# ------------------------------------------------------------- 1. what it is
c.setFont("B", 30); c.setFillColor(INK)
c.drawString(M, H - 82, "How our robot picks"); c.drawString(M, H - 118, "and sorts parts")
y = para("A simple guide in easy English", M, H - 128, 400, 13, GREY) - 16
pw, ph = W - 2 * M, 402
cx0, cy0, cx1, cy1 = 250, 60, 1250, 60 + 1000 * ph / pw
pic("overview", M, y, pw, ph, (cx0, cy0, cx1, int(cy1)))
P = lambda u, v: (M + (u - cx0) * pw / 1000, y - (v - cy0) * pw / 1000)
for t, lu, lv, u, v, col in (("Robot arm", 560, 190, 712, 230, INK), ("Gripper (the hand)", 1040, 300, 880, 215, INK),
                             ("Green area", 380, 470, 500, 530, GREEN), ("Red area", 480, 385, 640, 560, RED),
                             ("Blue area", 1080, 500, 865, 590, BLUE), ("Gear", 385, 700, 470, 640, INK), ("Bracket", 440, 775, 562, 655, INK),
                             ("Shaft", 600, 815, 624, 720, INK), ("Unknown", 850, 815, 804, 725, INK), ("Housing", 930, 745, 742, 658, INK), ("Table", 1120, 660, 1000, 640, INK)):
    tag(t, *P(lu, lv), *P(u, v), color=col)
y -= ph + 24
c.setFont("B", 16); c.setFillColor(INK); c.drawString(M, y - 8, "What does it do?")
y = para("There are five different parts on a table. You choose one part. The robot arm picks it up, carries it, "
         "and puts it in the correct coloured area.", M, y - 18, pw, 13) - 12
y = para("It is like sorting things at home: spoons go in one box, pens go in another box. "
         "Here the robot does the sorting.", M, y, pw, 13) - 12
para("Everything happens inside a computer. It is a <b>simulation</b>, like a very real video game. No real robot is moving. "
     "The camera is above this picture, so you cannot see it here.", M, y, pw, 13)
foot()

# ------------------------------------------------------------- 2. machines
y = head("The machines", "Think of the robot like a person. It has an arm, a hand and eyes.")
rows = [("arm", (380, 120, 1080, 820), "Robot arm", "like your arm", "This is the big arm. Its name is <b>UR7</b>. It has 6 joints, like your shoulder, elbow and wrist. "
         "The joints turn, so the hand can go to the right place."),
        ("gripper", (330, 280, 1000, 950), "Gripper", "like your hand", "This is the black hand at the end of the arm. Its name is <b>Robotiq 2F-85</b>. It has two fingers. "
         "The fingers close to hold a part. They open to let it go."),
        (None, None, "Top camera", "like your eyes", "This camera is about 1 metre above the table and looks down. Its name is <b>RealSense D455</b>. It takes a colour picture. "
         "It also measures how far away each thing is. This is how the parts were found."),
        ("gripper2", (560, 260, 1010, 710), "Hand camera", "a second eye", "This small white camera sits beside the hand. It moves with the hand and gives a close view. "
         "The Pick buttons do not need it. It is there to watch and for future work.")]
for name, crop, title, like, txt in rows:
    box(M, y, pw, 150)
    if name: pic(name, M + 10, y - 10, 130, 130, crop)
    else:                                              # drawing: camera looking down at the table
        x0, t0 = M + 10, y - 10
        c.setFillColor(HexColor("#dfe8ef")); c.roundRect(x0, t0 - 130, 130, 130, 7, stroke=0, fill=1)
        c.setFillColor(HexColor("#bfe3ec")); p = c.beginPath(); p.moveTo(x0 + 65, t0 - 30); p.lineTo(x0 + 14, t0 - 100); p.lineTo(x0 + 116, t0 - 100); p.close(); c.drawPath(p, stroke=0, fill=1)
        c.setFillColor(INK); c.roundRect(x0 + 42, t0 - 30, 46, 15, 4, stroke=0, fill=1)
        c.setFillColor(white); [c.circle(x0 + 52 + i * 13, t0 - 22.5, 3, stroke=0, fill=1) for i in range(3)]
        c.setFillColor(HexColor("#6b788a")); c.rect(x0 + 8, t0 - 106, 114, 6, stroke=0, fill=1); c.rect(x0 + 14, t0 - 124, 5, 18, stroke=0, fill=1); c.rect(x0 + 111, t0 - 124, 5, 18, stroke=0, fill=1)
        c.setFillColor(HexColor("#e0b400")); c.rect(x0 + 40, t0 - 100, 7, 22, stroke=0, fill=1)
        c.setFillColor(BLUE); c.rect(x0 + 64, t0 - 100, 13, 12, stroke=0, fill=1); c.setFillColor(HexColor("#9b45e0")); c.rect(x0 + 90, t0 - 100, 8, 18, stroke=0, fill=1)
    tx = M + 158
    c.setFont("B", 16); c.setFillColor(INK); c.drawString(tx, y - 32, title)
    c.setFont("R", 12); c.setFillColor(ACC); c.drawString(tx + c.stringWidth(title, "B", 16) + 9, y - 32, like)
    para(txt, tx, y - 42, pw - 176, 12.5)
    y -= 162
foot()

# ------------------------------------------------------------- 3. parts
y = head("The five parts", "These are the things the robot picks. In the simulation they are simple blocks, so they do not look exactly like real factory parts.")
parts = [("bracket", "Bracket", "Light grey block", "A metal piece that holds two things together. For example, it holds a shelf on a wall.", "9 cm long, 5 cm tall", "Green", GREEN),
         ("gear", "Gear", "Brown-grey round piece", "A gear is a wheel with teeth that turns other wheels in a machine. This one is still plain. The teeth are not cut yet.", "4.5 cm wide, 5.5 cm tall", "Green", GREEN),
         ("shaft", "Shaft", "Tall yellow stick", "A metal rod. In a machine it turns round and makes wheels or gears turn with it.", "2 cm wide, 10 cm tall", "Green", GREEN),
         ("housing", "Housing", "Small blue box", "A cover, like a phone case. It keeps a small sensor safe inside.", "5 cm wide, 4 cm tall", "Blue", BLUE),
         ("unknown", "Unknown", "Purple round stick", "A strange part. It does not match any part in the robot's list, so the robot calls it unknown.", "3 cm wide, 8 cm tall", "Red", RED)]
for k, name, look, what, size, area, col in parts:
    box(M, y, pw, 119)
    pic("part_" + k, M + 9, y - 9, 132, 101, (380, 250, 1020, 740) if k in ("shaft", "unknown") else (450, 280, 950, 780))
    tx = M + 156
    c.setFont("B", 15); c.setFillColor(INK); c.drawString(tx, y - 25, name)
    c.setFont("R", 11.5); c.setFillColor(GREY); c.drawString(tx + c.stringWidth(name, "B", 15) + 9, y - 25, look)
    yy = para(what, tx, y - 33, pw - 176, 12)
    para(f'Size: about {size}', tx, yy - 3, 220, 11, GREY)
    tag(f"Goes to {area}", M + pw - 60, y - 103, color=col)
    y -= 128
foot()

# ------------------------------------------------------------- 4. coloured areas
y = head("The green, red and blue areas", "The flat coloured pieces are the bins. A bin is a place to keep one kind of thing. Here they are flat, so you can see the parts easily.")
bw, bh = pw, 200
pic("done", M, y, bw, bh, (120, 300, 1280, 300 + int(1160 * bh / bw)))
y -= bh + 8
y = para("The finished table: every part is in its correct area.", M, y, pw, 10.5, GREY) - 16
for col, t, who, why in ((GREEN, "Green = metal parts", "Bracket, gear and shaft", "These three are all metal machine parts, so they stay together. Each one has its own corner, so they do not hit each other."),
                         (BLUE, "Blue = housing", "Housing", "This is a cover, not a metal machine part. So it has its own area."),
                         (RED, "Red = check this one", "Unknown", "The robot does not know this part. It must not mix with the good parts. So it goes to red, and a person can check it later.")):
    box(M, y, pw, 92); c.setFillColor(col); c.roundRect(M + 14, y - 74, 56, 56, 6, stroke=0, fill=1)
    c.setFont("B", 14.5); c.setFillColor(INK); c.drawString(M + 86, y - 25, t)
    para(f"<b>{who}.</b> {why}", M + 86, y - 32, pw - 104, 12)
    y -= 102
y = para("<b>Why sort them?</b> In a factory, the next worker or machine needs to find the right part fast. "
         "If everything is mixed, people lose time and make mistakes.", M, y - 6, pw, 12.5)
foot()

# ------------------------------------------------------------- 5. 6D pose
y = head("What is a 6D pose?", "To pick something up, you must know <b>where</b> it is and <b>how it is turned</b>. That is all a 6D pose is. It is 6 numbers: 3 for the place and 3 for the turn.")
cw = (pw - 14) / 2


def arrow(x0, y0, x1, y1, col):
    import math
    c.setStrokeColor(col); c.setFillColor(col); c.setLineWidth(2.6); c.line(x0, y0, x1, y1)
    for (ax, ay, bx, by) in ((x0, y0, x1, y1), (x1, y1, x0, y0)):
        a = math.atan2(by - ay, bx - ax); p = c.beginPath(); p.moveTo(bx + 5 * math.cos(a), by + 5 * math.sin(a))
        for s in (2.5, -2.5): p.lineTo(bx + 7 * math.cos(a + s), by + 7 * math.sin(a + s))
        p.close(); c.drawPath(p, stroke=0, fill=1)


def cube(x, y0, s=26, col=BLUE):
    e = s * .42
    for pts, f in ((((0, 0), (s, 0), (s, s), (0, s)), col), (((0, s), (s, s), (s + e, s + e), (e, s + e)), HexColor("#5b8df0")), (((s, 0), (s + e, e), (s + e, s + e), (s, s)), HexColor("#153f9c"))):
        p = c.beginPath(); p.moveTo(x + pts[0][0], y0 + pts[0][1]); [p.lineTo(x + a, y0 + b) for a, b in pts[1:]]; p.close(); c.setFillColor(f); c.drawPath(p, stroke=0, fill=1)


for i, (t, sub) in enumerate((("3 numbers for the place", "Where is it?"), ("3 numbers for the turn", "How is it turned?"))):
    x = M + i * (cw + 14); box(x, y, cw, 196)
    c.setFont("B", 14); c.setFillColor(INK); c.drawString(x + 14, y - 26, t); c.setFont("R", 12); c.setFillColor(ACC); c.drawString(x + 14, y - 43, sub)
    for j, lab in enumerate((("left or right", "near or far", "up or down"), ("turn around", "lean forward", "lean sideways"))[i]):
        bx = x + 12 + j * (cw - 24) / 3; mid = bx + (cw - 24) / 6; yb = y - 128
        if i == 0:
            cube(mid - 15, yb, 22); a = ((mid - 28, yb - 13, mid + 28, yb - 13), (mid - 26, yb - 22, mid + 20, yb - 4), (mid + 27, yb - 6, mid + 27, yb + 40))[j]
            arrow(*a, RED if j == 0 else GREEN if j == 1 else HexColor("#b36b00"))
        else:
            c.saveState(); c.translate(mid, yb + 14)
            if j == 0:                                  # seen from above, turned
                c.rotate(25); c.setFillColor(BLUE); c.rect(-19, -11, 38, 22, stroke=0, fill=1); c.restoreState(); c.setStrokeColor(RED); c.setLineWidth(2.6); c.arc(mid - 29, yb - 15, mid + 29, yb + 43, 200, 130)
            elif j == 1:                                # side view, leaning
                c.setStrokeColor(GREY); c.setLineWidth(1.5); c.line(-30, -22, 30, -22); c.translate(-8, -20); c.rotate(-20); c.setFillColor(BLUE); c.rect(0, 0, 17, 40, stroke=0, fill=1); c.restoreState(); c.setStrokeColor(GREEN); c.setLineWidth(2.6); c.arc(mid - 32, yb - 26, mid + 32, yb + 46, 15, 50)
            else:
                c.setStrokeColor(GREY); c.setLineWidth(1.5); c.line(-30, -22, 30, -22); c.translate(-10, -14); c.rotate(18); c.setFillColor(HexColor("#153f9c")); c.rect(0, 0, 30, 28, stroke=0, fill=1); c.restoreState(); c.setStrokeColor(HexColor("#b36b00")); c.setLineWidth(2.6); c.arc(mid - 32, yb - 22, mid + 32, yb + 42, 115, 50)
        c.setFont("R", 10.5); c.setFillColor(INK); c.drawCentredString(mid, y - 178, lab)
y -= 214
y = para("<b>Easy example.</b> Think of a pen on your desk. First you see where the pen is. Then you see which way it points. "
         "Then you turn your hand the same way and pick it up. The robot does the same, but with numbers.", M, y, pw, 12.5) - 18
c.setFont("B", 15); c.setFillColor(INK); c.drawString(M, y - 8, "A real example from our robot: the blue housing"); y -= 22
box(M, y, pw, 168); pic("part_housing", M + 10, y - 10, 148, 148, (480, 280, 940, 740))
tx = M + 176; yy = y - 14
for a, b in (("Left or right", "74 cm from the zero point"), ("Near or far", "20 cm from the zero point"), ("Up or down", "77 cm above the floor (the table is 75 cm high)"), ("Turn around", "about 27 degrees"), ("Lean forward and sideways", "almost 0, so it stands flat")):
    c.setFont("B", 11.5); c.setFillColor(INK); c.drawString(tx, yy - 11, a); c.setFont("R", 11.5); c.setFillColor(GREY); c.drawString(tx, yy - 25, b); yy -= 29.5
y = para("The zero point is one fixed spot in the room. All places are measured from there. The numbers are for the middle of the part.", M, y - 178, pw, 11, GREY)
foot()

# ------------------------------------------------------------- 6. how it is captured
y = head("How does the camera find the 6D pose?", "It takes one look from above. Then the computer works out the rest, step by step.")
ph2 = cw * 740 / 840
pic("camview", M, y, cw, ph2); pic("height", M + cw + 14, y, cw, ph2)
y -= ph2 + 6
para("<b>What the camera sees.</b> A normal colour picture from above.", M, y, cw - 6, 11, GREY)
y = para("<b>The height picture.</b> Dark blue is the table. Brighter colours are taller. The shaft is the tallest.", M + cw + 14, y, cw - 6, 11, GREY) - 18
for i, (t, s) in enumerate((("Look", "The arm moves away. The camera looks down and measures how far away every point is."),
                            ("Remove the table", "The computer knows how high the table is. It ignores the table and keeps only the things standing on it."),
                            ("Make groups", "Points that are close together are one part. Here it finds five groups, so there are five parts."),
                            ("Find the place", "The middle of each group is the place of the part. This gives the first 3 numbers."),
                            ("Find the turn", "It checks which way the long side points, and if the top is flat or leaning. This gives the other 3 numbers."),
                            ("Find the name", "It measures length, width and height, and compares them with its list. If nothing matches, the name is unknown."))):
    c.setFillColor(ACC); c.circle(M + 13, y - 15, 13, stroke=0, fill=1); c.setFillColor(white); c.setFont("B", 13); c.drawCentredString(M + 13, y - 19.6, str(i + 1))
    y = min(para(f"<b>{t}.</b> {s}", M + 38, y - 3, pw - 40, 12.5), y - 30) - 12
foot()

# ------------------------------------------------------------- 7. the pick
y = head("How does the robot pick a part?", "Here is the housing, step by step. The other parts work the same way.")
ph3 = cw * .70
for i, (n, t, s) in enumerate((("s1", "1. Go above", "The hand opens and stops a little above the part. The hand is turned to a good angle."),
                               ("s2", "2. Hold", "The hand goes down slowly. The two fingers close and hold the part."),
                               ("s3", "3. Lift", "The arm lifts the part 15 cm up, so it does not hit the other parts."),
                               ("s4", "4. Put down", "The arm moves over the correct area, goes down, and opens the fingers."))):
    x, t0 = M + (i % 2) * (cw + 14), y - (i // 2) * (ph3 + 78)
    pic(n, x, t0, cw, ph3, (330, 150, 1200, 150 + int(870 * .70)))
    c.setFont("B", 14); c.setFillColor(INK); c.drawString(x, t0 - ph3 - 20, t); para(s, x, t0 - ph3 - 26, cw - 6, 12)
y -= 2 * (ph3 + 78) + 4
y = para("<b>5. Go up and rest.</b> The hand goes straight up first, so it does not knock anything. Then the arm goes back to its rest place. "
         "One part takes about 50 seconds.", M, y, pw, 12.5) - 16
box(M, y, pw, 78, HexColor("#e8f3f6"))
para("<b>Good to know.</b> The camera look was done one time, and the places were saved. The Pick buttons use these saved places. "
     "They do not look again before each pick. So the parts must be at their start places.", M + 14, y - 10, pw - 28, 12)
foot()

# ------------------------------------------------------------- 8. use + summary
y = head("How do you use it?")
for i, s in enumerate(("Open the <b>POSECRAFT Workcell</b> page on the Cyberwave website.", "Press <b>SIMULATE</b> and wait until it is running.",
                       "On the right side, find <b>Workflow triggers</b>. There is one button for each part, for example <b>POSECRAFT Pick gear</b>.",
                       "Press the play button for the part you want. Any order is fine.",
                       "Wait about 50 seconds until the arm rests. Then press the next one. The robot does only one job at a time.",
                       "To start again, stop SIMULATE and start it again. All parts go back to their start places. Stop it when you finish, because it uses credits.")):
    c.setFillColor(ACC); c.circle(M + 13, y - 13, 13, stroke=0, fill=1); c.setFillColor(white); c.setFont("B", 13); c.drawCentredString(M + 13, y - 17.6, str(i + 1))
    y = min(para(s, M + 38, y - 2, pw - 40, 12.5), y - 28) - 11
y -= 14
c.setFont("B", 18); c.setFillColor(INK); c.drawString(M, y - 10, "Which part goes where?"); y -= 26
cols = [M + 12, M + 150, M + 330]
c.setFont("B", 11.5); c.setFillColor(GREY)
for x, t in zip(cols, ("Part", "What it looks like", "Where it goes")): c.drawString(x, y - 12, t)
y -= 20
for _, name, look, _, _, area, col in parts:
    c.setStrokeColor(LINE); c.setLineWidth(.8); c.line(M, y, M + pw, y)
    c.setFont("B", 12); c.setFillColor(INK); c.drawString(cols[0], y - 17, name); c.setFont("R", 12); c.drawString(cols[1], y - 17, look)
    c.setFillColor(col); c.roundRect(cols[2], y - 20, 13, 13, 3, stroke=0, fill=1)
    c.setFillColor(INK); c.drawString(cols[2] + 20, y - 17, area + {"Green": " (metal parts)", "Blue": " (housing)", "Red": " (check this one)"}[area]); y -= 26
y -= 20
box(M, y, pw, 122, HexColor("#e8f3f6"))
c.setFont("B", 16); c.setFillColor(INK); c.drawString(M + 16, y - 27, "In short")
para("The camera looks at the table. The computer finds where each part is and how it is turned. This is the 6D pose. "
     "You choose a part. The arm goes there, the hand holds it, and the robot puts it in the correct colour: "
     "green for metal parts, blue for the housing, and red for the part it does not know.", M + 16, y - 36, pw - 32, 12.5)
foot()
c.save(); print(page[0], "pages")
