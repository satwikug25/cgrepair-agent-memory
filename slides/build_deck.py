"""Build the project talk on the Grainger College of Engineering template.

Run:  uv run --with python-pptx python slides/build_deck.py
Out:  slides/CGRepair_Grainger.pptx
All numbers come from runs/base1_openai (see paper/main.tex).
"""
import copy
from pathlib import Path

from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Emu, Inches, Pt

HERE = Path(__file__).resolve().parent
NAVY = RGBColor(0x13, 0x28, 0x4B)
ORANGE = RGBColor(0xFF, 0x5F, 0x05)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
INK = RGBColor(0x1F, 0x2A, 0x3C)
MUTED = RGBColor(0x5E, 0x6A, 0x7D)
TINT = RGBColor(0xEE, 0xF1, 0xF5)
LGRAY = RGBColor(0xA9, 0xB2, 0xBF)

prs = Presentation(HERE / "template.pptx")
L = {l.name.strip(): l for l in prs.slide_layouts}

# drop the template's sample slides
sldIdLst = prs.slides._sldIdLst
for sldId in list(sldIdLst):
    prs.part.drop_rel(sldId.rId)
    sldIdLst.remove(sldId)


# ------------------------------------------------------------------ helpers -- #
def new(layout):
    return prs.slides.add_slide(L[layout])


def ph(slide, idx):
    for p in slide.placeholders:
        if p.placeholder_format.idx == idx:
            return p
    raise KeyError(idx)


def fill(slide, idx, paras, size=None, bold=None, color=None):
    """Fill a placeholder; paras is a str or a list of str (one paragraph each)."""
    tf = ph(slide, idx).text_frame
    paras = [paras] if isinstance(paras, str) else paras
    tf.text = paras[0]
    for t in paras[1:]:
        tf.add_paragraph().text = t
    for p in tf.paragraphs:
        for r in p.runs:
            if size:
                r.font.size = Pt(size)
            if bold is not None:
                r.font.bold = bold
            if color is not None:
                r.font.color.rgb = color


def size_cols(slide, titles=(38, 35, 39), bodies=(31, 34, 36)):
    for i in titles:
        for p in ph(slide, i).text_frame.paragraphs:
            for r in p.runs:
                r.font.size = Pt(22)
    for i in bodies:
        tf = ph(slide, i).text_frame
        for p in tf.paragraphs:
            p.space_after = Pt(12)
            p.line_spacing = 1.1
            for r in p.runs:
                r.font.size = Pt(17)


def drop_unused(slide):
    for p in list(slide.placeholders):
        if not (p.has_text_frame and p.text_frame.text.strip()) and \
                p.placeholder_format.type != 1:   # keep filled ones and titles
            p._element.getparent().remove(p._element)


def text(slide, x, y, w, h, paras, size=16, color=INK, bold=False, align=PP_ALIGN.LEFT,
         anchor=MSO_ANCHOR.TOP, font=None, space_after=6, name=None):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        tb.name = name
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    paras = [paras] if isinstance(paras, (str, tuple)) else paras
    for i, para in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_after = Pt(space_after)
        runs = para if isinstance(para, list) else [para]
        for r in runs:
            t, o = (r, {}) if isinstance(r, str) else r
            run = p.add_run()
            run.text = t
            f = run.font
            f.size = Pt(o.get("size", size))
            f.bold = o.get("bold", bold)
            f.italic = o.get("italic", False)
            f.color.rgb = o.get("color", color)
            if o.get("font", font):
                f.name = o.get("font", font)
    return tb


def box(slide, x, y, w, h, fill_rgb, shape=MSO_SHAPE.ROUNDED_RECTANGLE, name=None):
    s = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    s.fill.solid()
    s.fill.fore_color.rgb = fill_rgb
    s.line.fill.background()
    s.shadow.inherit = False
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        s.adjustments[0] = 0.08
    if name:
        s.name = name
    return s


def heading(slide, t):
    """Title for slides on the plain white layout, at one fixed position."""
    text(slide, 0.73, 0.95, 11.9, 0.8, t, size=32, color=NAVY, bold=True,
         font="Source Sans Pro SemiBold", name="Slide title")


def notes(slide, t):
    slide.notes_slide.notes_text_frame.text = t


# ------------------------------------------------------------------- slides -- #
# 1. Title
s = new("Title 1")
fill(s, 10, "Counterexample-Guided Local Repair of Continually Updated Agent Memories",
     size=34)
fill(s, 11, "Satwik Mallajosyula  ·  Tejna Dasari")
fill(s, 13, "CS 598  ·  December 2026")

# 2. Problem
s = new("Content White")
fill(s, 10, "Agent memories forget", size=40)
fill(s, 11, "Updates break solved tasks", size=22)
fill(s, 34, ["Agents improve by writing rules into a text memory that an LLM keeps rewriting "
             "(Dynamic Cheatsheet, ACE).",
             "Each rewrite is a small post-training update without weights, and it can forget "
             "(Zhang et al., 2026).",
             "In our run, two big consolidations shrank memory from 2,447 to 629 and 1,876 to "
             "591 words; accuracy dipped after each."], size=17)
drop_unused(s)
s.shapes.add_picture(str(HERE / "figs" / "stream.png"), Inches(6.55), Inches(1.55),
                     width=Inches(6.2))
text(s, 6.55, 6.18, 6.2, 0.4, "PropWorld Base-1 · gpt-5.4-mini · dashed: large consolidations",
     size=11, color=MUTED)

# 3. Two obvious fixes
s = new("2 Column")
fill(s, 10, "The obvious fixes both hurt")
fill(s, 11, "Roll back")
fill(s, 32, ["Restores the old task.",
             "Throws away everything the update learned: recent-task accuracy 0.91 → 0.32, "
             "14 new breakages per case."])
fill(s, 34, "Rewrite everything")
fill(s, 33, ["Fixes the old task with the failure in view.",
             "But a full rewrite is exactly the operation that caused the regression, so it "
             "can break other tasks."])
drop_unused(s)
text(s, 0.73, 6.0, 11.0, 0.5,
     [[("Our question: ", {"bold": True, "color": ORANGE}),
       ("can we fix one regression precisely and cheaply, keeping the recent gains?",
        {"color": NAVY})]], size=18)

# 4. Section: method
s = new("Section Divider")
fill(s, 10, "Method")

# 5. Pipeline
s = new("Blank Slide")
heading(s, "LocalPatch: diff, locate, patch, validate")
steps = [("1", "Diff", "Split M(t−1) and M(t) into clauses and diff them, ignoring usage counters."),
         ("2", "Locate", "Rank changed clauses by overlap with the counterexample: env token, "
                         "tools in old and new actions, property values."),
         ("3", "Patch", "LLM edits only the top clause, given the evidence. Everything else is "
                        "copied verbatim in code."),
         ("4", "Validate", "Score K=3 candidates on validation set B; commit only if the "
                           "acceptance rule passes, else keep M(t).")]
x0, w, gap = 0.73, 2.82, 0.21
for i, (n, t, d) in enumerate(steps):
    x = x0 + i * (w + gap)
    box(s, x, 2.0, w, 2.75, NAVY, name=f"Step {n}")
    c = box(s, x + 0.25, 2.25, 0.55, 0.55, ORANGE, shape=MSO_SHAPE.OVAL, name=f"Step {n} badge")
    tf = c.text_frame
    tf.text = n
    tf.paragraphs[0].alignment = PP_ALIGN.CENTER
    tf.paragraphs[0].runs[0].font.size = Pt(18)
    tf.paragraphs[0].runs[0].font.bold = True
    tf.paragraphs[0].runs[0].font.color.rgb = WHITE
    text(s, x + 0.95, 2.3, w - 1.1, 0.5, t, size=22, color=WHITE, bold=True)
    text(s, x + 0.25, 3.0, w - 0.5, 1.7, d, size=15, color=WHITE)
box(s, 0.73, 5.05, 11.9, 1.25, TINT, name="Objective")
text(s, 1.0, 5.2, 11.4, 1.0,
     [[("Objective  ", {"bold": True, "color": ORANGE}),
       ("J = Â_old + λ·Â_recent − β·EditSize", {"bold": True, "color": NAVY, "size": 18})],
      [("Accept only if  Â_old > Â_old(M(t))  and  Â_recent ≥ Â_recent(M(t)) − ε.   "
        "λ = 1, β = 0.5, ε = 0.1", {"color": INK, "size": 15})]], size=16)

# 6. Setup
s = new("3 Column")
fill(s, 10, "Experimental setup")
fill(s, 38, "World and memory")
fill(s, 31, ["PropWorld Base-1: 64 hidden rules (8 env tokens × 8 values).",
             "Dynamic Cheatsheet curator, 768 episodes, 192 updates, 33 checkpoints.",
             "gpt-5.4-mini for agent, curator and repairer."])
fill(s, 35, "Confirmed regressions")
fill(s, 34, ["Solved at checkpoint t−1, failed at t on detection set A.",
             "Kept only if 2 more samples agree at both checkpoints.",
             "Validation set B and test set C share no items with A or each other."])
fill(s, 39, "Seven conditions")
fill(s, 36, ["No repair, rollback, raw-episode retrieval, full rewrite.",
             "LocalPatch, minus counterexample, minus locality.",
             "Same evidence, K = 3 candidates and same validation for every LLM method."])
size_cols(s)
drop_unused(s)

# 7. Stats
s = new("Stats")
fill(s, 10, "The run in numbers")
fill(s, 11, "One stream, one budget")
fill(s, 31, ["Most flips from solved to failed were decoding noise; repeated sampling kept "
             "the 25 real regressions."])
for idx, v in [(33, "65"), (34, "candidate regressions"), (35, "25"), (36, "confirmed"),
               (37, "32"), (38, "transitions"), (39, "7"), (40, "methods compared"),
               (41, "$17.54"), (42, "total API cost"), (43, "128"), (44, "held-out test items")]:
    fill(s, idx, v, size=40 if v == "$17.54" else None)
drop_unused(s)

# 8. Section: results
s = new("Section Divider")
fill(s, 10, "Results")

# 9. Main table
s = new("Blank Slide")
heading(s, "Main results on held-out set C (25 cases)")
rows = [("Method", "Old task fixed", "Recent kept", "New breaks", "Tokens edited",
         "Cost / case", "Success"),
        ("No repair", "0.06", "0.91", "0.00", "0", "0¢", "8%"),
        ("Rollback", "0.76", "0.32", "14.00", "520", "0¢", "16%"),
        ("Raw episode", "0.24", "0.88", "2.24", "22", "0¢", "20%"),
        ("Full rewrite", "0.72", "0.86", "1.88", "26", "6.1¢", "40%"),
        ("LocalPatch (ours)", "0.60", "0.89", "1.16", "5", "3.7¢", "52%"),
        ("  − counterexample", "0.22", "0.88", "0.32", "1", "3.9¢", "20%"),
        ("  − locality", "0.58", "0.87", "1.68", "7", "6.5¢", "36%")]
tbl = s.shapes.add_table(len(rows), len(rows[0]), Inches(0.73), Inches(1.95), Inches(11.9),
                         Inches(3.7)).table
tbl.columns[0].width = Inches(2.9)
for j in range(1, 7):
    tbl.columns[j].width = Inches(1.5)
for i, r in enumerate(rows):
    for j, v in enumerate(r):
        cell = tbl.cell(i, j)
        cell.text = v
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = cell.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
        f = p.runs[0].font
        f.size = Pt(15)
        ours = r[0].startswith("LocalPatch")
        cell.fill.solid()
        if i == 0:
            cell.fill.fore_color.rgb = NAVY
            f.color.rgb, f.bold = WHITE, True
        elif ours:
            cell.fill.fore_color.rgb = RGBColor(0xFF, 0xE7, 0xD9)
            f.color.rgb, f.bold = NAVY, True
        else:
            cell.fill.fore_color.rgb = WHITE if i % 2 else TINT
            f.color.rgb = INK
text(s, 0.73, 5.85, 11.9, 0.6,
     "Success = old task fixed on ≥ half its test items and recent accuracy not below no "
     "repair. Cost = API cost of the repair, including validation.", size=12, color=MUTED)

# 10. Chart
s = new("Blank Slide")
heading(s, "Best success rate with the smallest edits")
cd = CategoryChartData()
order = ["LocalPatch", "Full rewrite", "− locality", "Raw episode", "− counterexample",
         "Rollback", "No repair"]
vals = [52, 40, 36, 20, 20, 16, 8]
cd.categories = list(reversed(order))
cd.add_series("Successful repair (%)", list(reversed(vals)))
gf = s.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED, Inches(0.73), Inches(1.85), Inches(7.0),
                        Inches(4.6), cd)
ch = gf.chart
ch.has_legend = False
ch.font.name = "Source Sans Pro"
ch.has_title = True
ch.chart_title.text_frame.text = "Successful repairs (% of 25 cases)"
tr = ch.chart_title.text_frame.paragraphs[0].runs[0].font
tr.size, tr.bold, tr.color.rgb = Pt(14), True, NAVY
plot = ch.plots[0]
plot.gap_width = 60
plot.has_data_labels = True
dl = plot.data_labels
dl.number_format, dl.number_format_is_linked = '0"%"', False
dl.position = XL_LABEL_POSITION.OUTSIDE_END
dl.font.size, dl.font.color.rgb = Pt(13), INK
ser = plot.series[0]
for i, cat in enumerate(cd.categories):
    pt = ser.points[i]
    pt.format.fill.solid()
    pt.format.fill.fore_color.rgb = ORANGE if cat.label == "LocalPatch" else LGRAY
va = ch.value_axis
va.maximum_scale, va.minimum_scale = 60, 0
va.has_major_gridlines = False
va.visible = False
ca = ch.category_axis
ca.tick_labels.font.size = Pt(13)
ca.tick_labels.font.color.rgb = INK
ca.format.line.color.rgb = LGRAY
for k, (big, small) in enumerate([("5 tokens", "edited on average vs 26 for full rewrite"),
                                  ("3.7¢", "per repair vs 6.1¢ for full rewrite"),
                                  ("0.89", "recent accuracy kept (no repair: 0.91)")]):
    y = 2.0 + k * 1.45
    box(s, 8.2, y, 4.43, 1.25, TINT, name=f"Callout {k + 1}")
    text(s, 8.45, y + 0.12, 4.0, 0.6, big, size=30, color=ORANGE, bold=True)
    text(s, 8.45, y + 0.72, 4.0, 0.45, small, size=14, color=INK)

# 11. Honest comparison vs full rewrite
s = new("2 Column")
fill(s, 10, "LocalPatch vs full rewrite, case by case")
fill(s, 11, "Where full rewrite wins")
fill(s, 32, ["Fixes the old task more often: 0.72 vs 0.60.",
             "Wins 9 cases, loses 6, 10 ties.",
             "Commits a repair in 80% of cases vs 64%."])
fill(s, 34, "Where LocalPatch wins")
fill(s, 33, ["Keeps recent accuracy: wins 7 cases, loses 2.",
             "Fewer new breakages: 1.16 vs 1.88 per case.",
             "Successful repairs: wins 6, loses 3."])
drop_unused(s)
text(s, 0.73, 6.0, 11.9, 0.5,
     [[("Honest reading: ", {"bold": True, "color": ORANGE}),
       ("a trade-off, not a win. None of these differences is significant with 25 cases "
        "(sign test p ≥ 0.5).", {"color": NAVY})]], size=17)

# 12. Ablations
s = new("Blank Slide")
heading(s, "Ablations: what makes it work")
for k, (big, title, lines) in enumerate([
        ("0.60 → 0.22", "Remove the counterexample",
         ["Old-task recovery collapses; commit rate 64% → 24%.",
          "LocalPatch wins 11 cases, loses 0 (p = 0.001).",
          "Without knowing what broke, edits are near no-ops."]),
        ("52% → 36%", "Remove locality",
         ["Same old-task recovery (0.58 vs 0.60).",
          "More new breakages (1.68 vs 1.16) and 1.8× the cost.",
          "Locality buys safety, not recovery."])]):
    x = 0.73 + k * 6.1
    box(s, x, 1.95, 5.8, 4.3, TINT, name=f"Ablation {k + 1}")
    text(s, x + 0.35, 2.15, 5.1, 0.5, title, size=20, color=NAVY, bold=True)
    text(s, x + 0.35, 2.75, 5.1, 1.0, big, size=44, color=ORANGE, bold=True)
    text(s, x + 0.35, 3.9, 5.1, 2.2, lines, size=16, color=INK, space_after=8)

# 13. Limitations
s = new("Blank Slide")
heading(s, "Limitations")
cards = [("Small scale", "25 cases from one stream, world, memory system and model: wide "
                         "confidence intervals."),
         ("Synthetic world", "PropWorld uses nonce tokens and known rules; transfer to real "
                             "tasks is untested."),
         ("Coarse clauses", "DC packs many rules into a few big blocks, so one clause can be "
                            "long."),
         ("Noisy validation", "About 4 old and 3 recent probe items per case; mechanism labels "
                              "still need hand-checking.")]
for k, (t, d) in enumerate(cards):
    x, y = 0.73 + (k % 2) * 6.1, 1.95 + (k // 2) * 2.2
    box(s, x, y, 5.8, 1.95, TINT, name=f"Limitation {k + 1}")
    text(s, x + 0.35, y + 0.25, 5.1, 0.5, t, size=20, color=NAVY, bold=True)
    text(s, x + 0.35, y + 0.85, 5.1, 1.0, d, size=16, color=INK)

# 14. Future work: post-training
s = new("Content Blue - 3 Column")
fill(s, 10, "Future work: post-training")
fill(s, 38, "SFT")
fill(s, 31, ["Fine-tune on patches that passed the acceptance rule.",
             "LoRA on an open 7–8B model served with vLLM."])
fill(s, 35, "DPO")
fill(s, 34, ["The K candidates per case, ranked by J, are ready-made preference pairs."])
fill(s, 39, "RL (GRPO)")
fill(s, 36, ["J itself is a verifiable reward; the edit penalty discourages pasting answers.",
             "Test on held-out world seeds."])
size_cols(s)
drop_unused(s)

# 15. Takeaways
s = new("Content Blue")
fill(s, 10, "Takeaways")
fill(s, 11, "Repair, don't roll back")
fill(s, 34, ["Memory regressions are real and hidden by aggregate accuracy: 25 confirmed in "
             "one run.",
             "A one-clause, counterexample-guided patch gives the best success rate (52%) with "
             "about 5 edited tokens.",
             "The counterexample matters most; locality mainly prevents collateral damage.",
             "Validated patches are free supervision for post-training a dedicated repairer."])
drop_unused(s)

# 16. Thank you
s = new("Thank You")
fill(s, 0, "Thank You")
fill(s, 19, "Questions?")
fill(s, 20, "Satwik Mallajosyula · Tejna Dasari  ·  University of Illinois Urbana-Champaign")

# ----------------------------------------------------------- speaker script -- #
SCRIPT = [
# 1 Title
"""[~30 s]
Hi everyone. We're Satwik and Tejna, and our project is "Counterexample-Guided Local Repair of Continually Updated Agent Memories."

The one-sentence version: when an agent rewrites its own memory and that rewrite breaks a task it used to solve, can we fix that one regression precisely, without throwing away everything the update gained?""",

# 2 Problem
"""[~1 min 15 s]
Some background first. A popular way for LLM agents to improve without touching weights is to keep a text memory, a cheatsheet of rules, that an LLM keeps rewriting as the agent sees more tasks. Dynamic Cheatsheet and ACE are two examples.

You can think of each rewrite as a small post-training step, just in text instead of weights. And like any post-training step, it can cause forgetting. Zhang et al. 2026 showed this happens with these memories.

The plot on the right is our own run on PropWorld. On top, accuracy climbs quickly and then plateaus. On the bottom, memory size grows and then suddenly collapses at the two dashed lines, from about 2,400 words down to about 600, and again from about 1,900 to about 600. Accuracy dips after each one.

The important point is that the aggregate curve hides a lot of churn underneath. Across 32 checkpoint transitions, 65 individual tasks flipped from solved to failed. Those flips are what we try to repair.""",

# 3 Obvious fixes
"""[~1 min]
There are two obvious things you could do when an update breaks a task.

First, roll back to the previous memory. That does bring the old task back. But it throws away everything the update learned. In our test set, accuracy on recent tasks drops from 0.91 to 0.32, and each rollback breaks about 14 other tasks on average.

Second, ask an LLM to rewrite the whole memory with the failure in view. That often fixes the old task. But a full rewrite is exactly the kind of operation that caused the regression in the first place, so it can break other things.

So our question is: can we fix one regression precisely and cheaply, while keeping the recent gains?""",

# 4 Section: Method
"""[~5 s]
Let me walk through how our method works.""",

# 5 Pipeline
"""[~1 min 30 s]
We call the method LocalPatch. It has four steps.

One, diff. We split the memory before and after the update into clauses and diff them, ignoring things like usage counters that change on every update.

Two, locate. We rank the changed clauses by how much they overlap with the counterexample. The counterexample is the failing task plus what the agent did before and after the update: the environment token, the tools used in the old and new actions, and the property values involved.

Three, patch. An LLM edits only the top-ranked clause, given that evidence. Everything else is copied verbatim in code. That matters: locality is enforced by splicing in code, not by asking the model nicely to leave things alone.

Four, validate. We generate K equals 3 candidate patches and score them on a separate validation set. We commit a patch only if it passes the acceptance rule; otherwise we keep the current memory.

The objective at the bottom rewards fixing old tasks, keeping recent accuracy, and penalizes edit size. A patch is accepted only if old-task accuracy strictly improves and recent accuracy drops by no more than epsilon, 0.1.""",

# 6 Setup
"""[~1 min]
For the setup: we use PropWorld Base-1 from Zhang et al. It has 64 hidden rules, 8 environment tokens times 8 values, so every answer can be scored exactly. The memory is a Dynamic Cheatsheet curator. We ran 768 episodes with 192 memory updates and saved 33 checkpoints. gpt-5.4-mini plays the agent, the curator and the repairer.

A regression counts as confirmed only if a task was solved at checkpoint t minus 1 and failed at t, and two more samples agree at both checkpoints. We use three disjoint item sets: A to detect regressions, B to validate patches, and C, 128 held-out items, for all the numbers we report.

We compare seven conditions: no repair, rollback, raw-episode retrieval, full rewrite, LocalPatch, and two ablations of LocalPatch. Every LLM-based method gets the same evidence, the same K equals 3 candidates and the same validation, so the comparison is fair.""",

# 7 Stats
"""[~45 s]
The whole run in numbers. 65 candidate regressions across 32 transitions. After repeated sampling, only 25 held up. The other 40 were decoding noise, so confirmation really matters here; otherwise you'd be "repairing" tasks that were never broken.

We compare seven methods and evaluate on 128 held-out items. The whole project cost $17.54 in API calls: $6.85 for the memory stream, 33 cents for mining regressions, and $10.36 for repair and evaluation.""",

# 8 Section: Results
"""[~5 s]
Now the results.""",

# 9 Main table
"""[~1 min 30 s]
This is the main table on the held-out set, over the 25 confirmed cases.

No repair, the first row, keeps recent accuracy at 0.91 but only fixes the old task 6% of the time.

Rollback fixes the old task most often, 0.76, but recent accuracy falls to 0.32 and it breaks 14 tasks per case, so its success rate is only 16%.

Retrieving the raw episode barely helps: 0.24.

Full rewrite fixes the old task 72% of the time, but it edits about 26 tokens, costs 6.1 cents, and causes nearly 1.9 new breakages per case.

Our method, LocalPatch, highlighted in orange, fixes the old task 60% of the time, keeps recent accuracy at 0.89, causes fewer new breakages than full rewrite or rollback, 1.16 per case, edits about 5 tokens and costs 3.7 cents. Its success rate, 52%, is the highest.

Success means both: the old task fixed on at least half its test items and recent accuracy no worse than no repair.""",

# 10 Chart
"""[~45 s]
Here is the success rate as a chart. LocalPatch at 52%, then full rewrite at 40%, then the no-locality ablation at 36%, and everything else at 20% or below.

The callouts on the right show why: LocalPatch edits about 5 tokens on average versus 26 for full rewrite, it costs 3.7 cents versus 6.1, and it keeps recent accuracy at 0.89, almost exactly what you get with no repair at all.

It's the cheapest LLM-based method because it generates one clause, not a whole memory.""",

# 11 vs full rewrite
"""[~1 min]
We want to be honest about the comparison with full rewrite, since that's the strongest baseline.

Looking case by case, full rewrite fixes the old task more often: 0.72 versus 0.60. It wins 9 cases, loses 6, with 10 ties, and it commits a repair 80% of the time versus our 64%.

LocalPatch wins on safety: it keeps recent accuracy better in 7 cases and worse in only 2, it causes fewer new breakages, and it has more successful repairs, 6 to 3.

But with only 25 cases, none of these differences is statistically significant; the sign-test p-values are all 0.5 or higher. So the right reading is a trade-off: full rewrite recovers more, LocalPatch breaks less and costs less. Against rollback, raw episode and no repair, though, the differences are significant.""",

# 12 Ablations
"""[~1 min]
The ablations tell us which part of the method matters.

On the left, we remove the counterexample, so the repairer only sees the diff, not what went wrong. Old-task recovery collapses from 0.60 to 0.22, and the commit rate drops from 64% to 24%. LocalPatch wins 11 cases and loses none, p equals 0.001. Without knowing what broke, the model's edits are basically no-ops.

On the right, we remove locality, so the model rewrites the whole memory but still sees the counterexample. Old-task recovery is about the same, 0.58. But new breakages go up from 1.16 to 1.68, it costs 1.8 times as much, and success falls from 52% to 36%.

So the counterexample is what makes the repair work, which matches results in counterexample-guided learning. Locality buys safety, not recovery, which is consistent with what ACE found about incremental updates.""",

# 13 Limitations
"""[~1 min]
There are real limitations.

The scale is small: 25 cases from a single stream, one world, one memory system and one model, so our confidence intervals are wide.

PropWorld is synthetic. It uses nonce tokens and known rules, which is what lets us score exactly, but we haven't tested transfer to real tasks.

The clauses are coarse. Dynamic Cheatsheet packs many rules into a few big blocks, so "one clause" can still be a long piece of text.

And validation is noisy: each case has only about 4 old-task and 3 recent-task probe items. Our labels for why each regression happened are automatic and still need to be checked by hand.""",

# 14 Future work
"""[~1 min]
The natural next step, and the connection to this course, is post-training a dedicated repairer.

The pipeline already produces training data. For SFT, we can fine-tune on the patches that passed the acceptance rule, for example LoRA on an open 7 to 8 billion parameter model served with vLLM on the campus cluster.

For DPO, each case already has K candidate patches ranked by the objective J, which gives us preference pairs for free.

And for RL, J itself is a verifiable reward because PropWorld scores every answer exactly. The edit-size penalty discourages the model from just pasting answers into memory. We'd evaluate on held-out world seeds.

Beyond the repairer, the same signal could train the locator, or even the curator itself so it causes fewer regressions in the first place.""",

# 15 Takeaways
"""[~45 s]
To wrap up, four takeaways.

One: memory regressions are real, and aggregate accuracy hides them. We found 25 confirmed ones in a single run.

Two: a one-clause, counterexample-guided patch gives the best success rate, 52%, while editing only about 5 tokens.

Three: the counterexample is the ingredient that matters most; locality mainly prevents collateral damage.

Four: validated patches are free supervision for post-training a dedicated repairer.

In short: repair, don't roll back.""",

# 16 Thank you
"""[~5 s]
Thank you. We're happy to take questions.

[Possible questions]
- Why not just always use full rewrite? It recovers more old tasks, but it breaks more and costs more, and the difference in recovery is not significant at n = 25.
- Why were 40 of 65 candidates rejected? Single-sample flips are mostly decoding noise; we needed agreement across repeated samples at both checkpoints.
- How is the clause located? Token overlap between each changed clause and the counterexample (environment token, tools, property values), not an LLM call.
- Would this work on ACE? ACE has finer-grained bullets, so locality should be even easier there; we haven't run it yet.""",
]
assert len(SCRIPT) == len(prs.slides), (len(SCRIPT), len(prs.slides))
for sl, t in zip(prs.slides, SCRIPT):
    notes(sl, t)

out = HERE / "CGRepair_Grainger.pptx"
prs.save(out)
print("saved", out, "slides:", len(prs.slides))
