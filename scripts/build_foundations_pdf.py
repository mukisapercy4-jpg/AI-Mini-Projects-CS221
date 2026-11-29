"""Build a dedicated, standalone PDF for Assignment 1: Foundations Theoretical Solutions."""

from __future__ import annotations

import html
import re
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    KeepTogether,
    PageBreak,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "theoretical" / "theoretical_foundations.pdf"
FONT_DIR = Path("C:/Windows/Fonts")


def inline_markup(text: str) -> str:
    """Convert common Markdown and LaTeX notation into safe ReportLab markup."""
    out = html.escape(text, quote=False)
    out = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", out)
    out = re.sub(r"\$\$(.+?)\$\$", r"\1", out)
    out = re.sub(r"\$([^$]+)\$", r"\1", out)
    out = re.sub(r"\\\((.+?)\\\)", r"\1", out)
    out = re.sub(r"\\\[(.+?)\\\]", r"\1", out)
    replacements = {
        r"\text{": "", r"\mathrm{": "", r"\mathbf{": "", r"\mathcal{": "",
        r"\operatorname{": "", r"\hat{": "", r"\bar{": "", r"\vec{": "",
        r"\begin{cases}": "cases: ", r"\end{cases}": "",
        r"\cdot": " · ", r"\times": " × ", r"\nabla": "∇", r"\sum": "∑",
        r"\prod": "∏", r"\max": "max", r"\min": "min", r"\argmax": "arg max",
        r"\argmin": "arg min", r"\log": "log", r"\exp": "exp", r"\sqrt": "√",
        r"\rightarrow": "→", r"\Rightarrow": "⇒", r"\implies": " ⇒ ", r"\iff": " ⇔ ",
        r"\leq": "≤", r"\geq": "≥", r"\le": "≤", r"\ge": "≥", r"\neq": "≠", r"\approx": "≈",
        r"\in": " ∈ ", r"\notin": " ∉ ", r"\forall": "∀", r"\exists": "∃",
        r"\mid": "|", r"\cdots": "…", r"\ldots": "…", r"\infty": "∞",
        r"\alpha": "α", r"\beta": "β", r"\gamma": "γ", r"\lambda": "λ",
        r"\eta": "η", r"\theta": "θ", r"\phi": "φ", r"\pi": "π",
        r"\mu": "μ", r"\sigma": "σ", r"\epsilon": "ε", r"\Delta": "Δ",
        r"\mathbb{R}": "ℝ", r"\text{nnz}": "nnz", r"\%": "%", r"\_": "_",
        r"\{": "{", r"\}": "}", r"\|": "‖", r"\quad": "  ", r"\qquad": "    ",
        r"\left": "", r"\right": "", r"\leftarrow": " ← ", r"\to": "→",
        r"\succeq": " ≽ ", r"\succ": " ≻ ", r"\mathbf{I}": "I",
    }
    for old in sorted(replacements, key=len, reverse=True):
        out = out.replace(old, replacements[old])
    out = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"(\1)/(\2)", out)
    out = out.replace(r"\\", "; ").replace("&amp;", " ")
    out = re.sub(r"([A-Za-z0-9)])_\{([^{}]+)\}", r"\1<sub>\2</sub>", out)
    out = re.sub(r"([A-Za-z0-9)])_([A-Za-z0-9])", r"\1<sub>\2</sub>", out)
    out = re.sub(r"([A-Za-z0-9)])\^\{([^{}]+)\}", r"\1<super>\2</super>", out)
    out = re.sub(r"([A-Za-z0-9)])\^([A-Za-z0-9])", r"\1<super>\2</super>", out)
    out = out.replace("**", "§B§").replace("*", "§I§")
    out = re.sub(r"§B§(.+?)§B§", r"<b>\1</b>", out)
    out = re.sub(r"§I§(.+?)§I§", r"<i>\1</i>", out)
    out = re.sub(r"`([^`]+)`", r"<font name='CourseMono'>\1</font>", out)
    out = re.sub(r"\\[a-zA-Z]+", "", out)
    out = out.replace("{", "").replace("}", "")
    return out


def build_pdf() -> None:
    pdfmetrics.registerFont(TTFont("CourseSans", str(FONT_DIR / "arial.ttf")))
    pdfmetrics.registerFont(TTFont("CourseSans-Bold", str(FONT_DIR / "arialbd.ttf")))
    pdfmetrics.registerFont(TTFont("CourseSans-Italic", str(FONT_DIR / "ariali.ttf")))
    pdfmetrics.registerFont(TTFont("CourseMono", str(FONT_DIR / "consola.ttf")))

    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(
        name="doc_title",
        fontName="CourseSans-Bold",
        fontSize=18,
        leading=22,
        textColor=colors.HexColor("#17324D"),
        alignment=TA_CENTER,
        spaceAfter=4
    ))
    styles.add(ParagraphStyle(
        name="doc_subtitle",
        fontName="CourseSans-Bold",
        fontSize=13,
        leading=17,
        textColor=colors.HexColor("#225B83"),
        alignment=TA_CENTER,
        spaceAfter=12
    ))
    styles.add(ParagraphStyle(
        name="meta_label",
        fontName="CourseSans-Bold",
        fontSize=8.5,
        leading=12,
        textColor=colors.HexColor("#17324D")
    ))
    styles.add(ParagraphStyle(
        name="meta_val",
        fontName="CourseSans",
        fontSize=8.5,
        leading=12,
        textColor=colors.HexColor("#2C3E50")
    ))
    styles.add(ParagraphStyle(
        name="h1_custom",
        fontName="CourseSans-Bold",
        fontSize=13,
        leading=17,
        textColor=colors.HexColor("#17324D"),
        spaceBefore=12,
        spaceAfter=6,
        keepWithNext=True
    ))
    styles.add(ParagraphStyle(
        name="h2_custom",
        fontName="CourseSans-Bold",
        fontSize=10.5,
        leading=14.5,
        textColor=colors.HexColor("#225B83"),
        spaceBefore=8,
        spaceAfter=4,
        keepWithNext=True
    ))
    styles.add(ParagraphStyle(
        name="body_custom",
        fontName="CourseSans",
        fontSize=9,
        leading=13.5,
        alignment=TA_LEFT,
        spaceAfter=5
    ))
    styles.add(ParagraphStyle(
        name="bullet_custom",
        fontName="CourseSans",
        fontSize=8.8,
        leading=13,
        leftIndent=14,
        firstLineIndent=-8,
        spaceAfter=3
    ))
    styles.add(ParagraphStyle(
        name="equation_box",
        fontName="CourseSans",
        fontSize=8.8,
        leading=13,
        leftIndent=12,
        rightIndent=12,
        backColor=colors.HexColor("#F2F6FA"),
        borderPadding=5,
        spaceBefore=4,
        spaceAfter=6
    ))

    width, height = A4
    doc = BaseDocTemplate(
        str(OUTPUT),
        pagesize=A4,
        leftMargin=20 * mm,
        rightMargin=20 * mm,
        topMargin=20 * mm,
        bottomMargin=18 * mm,
        title="Assignment 1: Foundations Theoretical Solutions",
        author="Ssenyondo Henry"
    )
    frame = Frame(doc.leftMargin, doc.bottomMargin, width - doc.leftMargin - doc.rightMargin, height - doc.topMargin - doc.bottomMargin, id="normal")

    def footer(canvas, document):
        canvas.saveState()
        canvas.setStrokeColor(colors.HexColor("#C8D2DC"))
        canvas.line(20 * mm, 13 * mm, width - 20 * mm, 13 * mm)
        canvas.setFont("CourseSans", 8)
        canvas.setFillColor(colors.HexColor("#536679"))
        canvas.drawString(20 * mm, 8.5 * mm, "Makerere University | CS221 AI Mini-Projects | Section 1: Foundations")
        canvas.drawRightString(width - 20 * mm, 8.5 * mm, f"Author: Ssenyondo Henry (2500703582) | Page {document.page}")
        canvas.restoreState()

    doc.addPageTemplates([PageTemplate(id="foundations", frames=frame, onPage=footer)])

    story = []

    # Title Banner
    story.append(Paragraph("Makerere University — Department of Computer Science", styles["doc_title"]))
    story.append(Paragraph("Artificial Intelligence Mini-Projects (CS221 Aligned)<br/><b>Assignment 1: Foundations Theoretical Solutions</b>", styles["doc_subtitle"]))

    # Author Metadata Card
    meta_data = [
        [Paragraph("Author / Student Name:", styles["meta_label"]), Paragraph("Ssenyondo Henry", styles["meta_val"]),
         Paragraph("Student / Reg No:", styles["meta_label"]), Paragraph("2500703582", styles["meta_val"])],
        [Paragraph("Email Address:", styles["meta_label"]), Paragraph("ssenyondohenry644@gmail.com", styles["meta_val"]),
         Paragraph("Assigned Module:", styles["meta_label"]), Paragraph("Section 1: Foundations (<code>foundations</code>)", styles["meta_val"])],
        [Paragraph("Coursework Alignment:", styles["meta_label"]), Paragraph("Stanford CS221: Principles & Techniques", styles["meta_val"]),
         Paragraph("Submission Date:", styles["meta_label"]), Paragraph("December 2026", styles["meta_val"])],
    ]
    meta_table = Table(meta_data, colWidths=[42 * mm, 45 * mm, 38 * mm, 45 * mm])
    meta_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F8FAFC")),
        ("BOX", (0, 0), (-1, -1), 0.8, colors.HexColor("#CBD5E1")),
        ("INNERGRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#E2E8F0")),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
    ]))
    story.append(meta_table)
    story.append(Spacer(1, 10))

    # SECTION 1
    story.append(Paragraph("1. Sparse Vector Representations & Computational Complexity", styles["h1_custom"]))

    story.append(Paragraph("1.1 Time Complexity of Sparse Dot Product", styles["h2_custom"]))
    story.append(Paragraph(
        "Let <b>v</b><sub>1</sub> and <b>v</b><sub>2</sub> be two sparse feature vectors represented as hash tables (Python dictionaries) "
        "where nnz(<b>v</b><sub>1</sub>) and nnz(<b>v</b><sub>2</sub>) denote the number of non-zero entries in each vector respectively.",
        styles["body_custom"]
    ))
    story.append(Paragraph(
        "A naive iteration over <b>v</b><sub>1</sub> queries every key against <b>v</b><sub>2</sub>, taking <i>O</i>(nnz(<b>v</b><sub>1</sub>)) operations. "
        "However, by inspecting the lengths of both dictionaries beforehand and iterating strictly over the smaller dictionary:",
        styles["body_custom"]
    ))
    story.append(Paragraph(
        "<b>Time Complexity</b> = <i>O</i>(min(nnz(<b>v</b><sub>1</sub>), nnz(<b>v</b><sub>2</sub>)))",
        styles["equation_box"]
    ))
    story.append(Paragraph(
        "Because hash table lookups require <i>O</i>(1) average time, this implementation is asymptotically optimal. "
        "In machine learning problems with large vocabularies (e.g. natural language processing where <i>D</i> &gt;&gt; nnz(<b>v</b>)), "
        "this sparse computation significantly outperforms dense representations which mandate <i>O</i>(<i>D</i>) time and space.",
        styles["body_custom"]
    ))

    story.append(Paragraph("1.2 The Cauchy-Schwarz Inequality in Feature Spaces", styles["h2_custom"]))
    story.append(Paragraph(
        "For any two real vectors <b>u</b>, <b>v</b> ∈ ℝ<sup>D</sup> equipped with the standard Euclidean inner product, the Cauchy-Schwarz inequality asserts:",
        styles["body_custom"]
    ))
    story.append(Paragraph(
        "|<b>u</b> · <b>v</b>| ≤ ‖<b>u</b>‖<sub>2</sub> ‖<b>v</b>‖<sub>2</sub>",
        styles["equation_box"]
    ))
    story.append(Paragraph(
        "<b>Equality Condition:</b> Equality holds if and only if <b>u</b> and <b>v</b> are linearly dependent (i.e. <b>u</b> = α<b>v</b> for scalar α ∈ ℝ).<br/>"
        "<b>Geometric Significance in ML:</b> This inequality guarantees that feature projections and cosine similarities are bounded between [-1, 1]. "
        "In linear classification (e.g. Perceptron and Support Vector Machines), it establishes upper bounds on the geometric margin and ensures that normalizing feature vectors bounds the gradient step magnitudes.",
        styles["body_custom"]
    ))

    story.append(Spacer(1, 6))

    # SECTION 2
    story.append(Paragraph("2. Probability Foundations & Maximum Likelihood Estimation (MLE)", styles["h1_custom"]))

    story.append(Paragraph("2.1 Bernoulli Distribution Parameter Derivation", styles["h2_custom"]))
    story.append(Paragraph(
        "Consider <i>n</i> independent and identically distributed observations <i>X</i><sub>1</sub>, …, <i>X</i><sub>n</sub> ~ Bernoulli(<i>p</i>), where <i>X</i><sub>i</sub> ∈ {0, 1}. "
        "The likelihood function is:",
        styles["body_custom"]
    ))
    story.append(Paragraph(
        "<i>L</i>(<i>p</i>) = ∏<sub>i=1</sub><sup>n</sup> <i>p</i><sup>X<sub>i</sub></sup> (1 - <i>p</i>)<sup>1 - X<sub>i</sub></sup>",
        styles["equation_box"]
    ))
    story.append(Paragraph(
        "Taking the natural logarithm yields the log-likelihood function ℓ(<i>p</i>):",
        styles["body_custom"]
    ))
    story.append(Paragraph(
        "ℓ(<i>p</i>) = ∑<sub>i=1</sub><sup>n</sup> [ <i>X</i><sub>i</sub> log <i>p</i> + (1 - <i>X</i><sub>i</sub>) log(1 - <i>p</i>) ] "
        "= (∑<sub>i=1</sub><sup>n</sup> <i>X</i><sub>i</sub>) log <i>p</i> + (<i>n</i> - ∑<sub>i=1</sub><sup>n</sup> <i>X</i><sub>i</sub>) log(1 - <i>p</i>)",
        styles["equation_box"]
    ))
    story.append(Paragraph(
        "Taking the first derivative with respect to parameter <i>p</i> and setting it to zero to find the critical point:",
        styles["body_custom"]
    ))
    story.append(Paragraph(
        "dℓ/d<i>p</i> = (∑<sub>i=1</sub><sup>n</sup> <i>X</i><sub>i</sub>)/<i>p</i> - (<i>n</i> - ∑<sub>i=1</sub><sup>n</sup> <i>X</i><sub>i</sub>)/(1 - <i>p</i>) = 0",
        styles["equation_box"]
    ))
    story.append(Paragraph(
        "Multiplying both sides by <i>p</i>(1 - <i>p</i>):<br/>"
        "(1 - <i>p</i>) ∑<sub>i=1</sub><sup>n</sup> <i>X</i><sub>i</sub> = <i>p</i> (<i>n</i> - ∑<sub>i=1</sub><sup>n</sup> <i>X</i><sub>i</sub>) "
        "⇒ ∑<sub>i=1</sub><sup>n</sup> <i>X</i><sub>i</sub> = <i>n</i> <i>p</i> "
        "⇒ <b><i>p̂</i><sub>MLE</sub> = (1/<i>n</i>) ∑<sub>i=1</sub><sup>n</sup> <i>X</i><sub>i</sub></b>",
        styles["equation_box"]
    ))
    story.append(Paragraph(
        "<b>Second Derivative Concavity Check:</b><br/>"
        "d<sup>2</sup>ℓ/d<i>p</i><sup>2</sup> = - (∑ <i>X</i><sub>i</sub>)/<i>p</i><sup>2</sup> - (<i>n</i> - ∑ <i>X</i><sub>i</sub>)/(1 - <i>p</i>)<sup>2</sup> &lt; 0 for all <i>p</i> ∈ (0, 1). "
        "Since the second derivative is strictly negative everywhere on the parameter domain, ℓ(<i>p</i>) is strictly concave and <i>p̂</i><sub>MLE</sub> represents the unique global maximum.",
        styles["body_custom"]
    ))

    story.append(Paragraph("2.2 Univariate Gaussian Distribution Parameters", styles["h2_custom"]))
    story.append(Paragraph(
        "Let <i>X</i><sub>1</sub>, …, <i>X</i><sub>n</sub> ~ 𝒩(μ, σ<sup>2</sup>) be i.i.d. Gaussian random variables. The log-likelihood function is given by:",
        styles["body_custom"]
    ))
    story.append(Paragraph(
        "ℓ(μ, σ<sup>2</sup>) = - (<i>n</i>/2) log(2π) - (<i>n</i>/2) log(σ<sup>2</sup>) - (1 / 2σ<sup>2</sup>) ∑<sub>i=1</sub><sup>n</sup> (<i>X</i><sub>i</sub> - μ)<sup>2</sup>",
        styles["equation_box"]
    ))
    story.append(Paragraph("<b>1. MLE for Mean μ:</b>", styles["body_custom"]))
    story.append(Paragraph(
        "∂ℓ/∂μ = (1 / σ<sup>2</sup>) ∑<sub>i=1</sub><sup>n</sup> (<i>X</i><sub>i</sub> - μ) = 0 "
        "⇒ ∑<sub>i=1</sub><sup>n</sup> <i>X</i><sub>i</sub> = <i>n</i>μ "
        "⇒ <b>μ̂<sub>MLE</sub> = (1/<i>n</i>) ∑<sub>i=1</sub><sup>n</sup> <i>X</i><sub>i</sub> = <i>X̄</i></b>",
        styles["equation_box"]
    ))
    story.append(Paragraph("<b>2. MLE for Variance σ<sup>2</sup>:</b>", styles["body_custom"]))
    story.append(Paragraph(
        "∂ℓ/∂(σ<sup>2</sup>) = - <i>n</i> / (2σ<sup>2</sup>) + (1 / 2(σ<sup>2</sup>)<sup>2</sup>) ∑<sub>i=1</sub><sup>n</sup> (<i>X</i><sub>i</sub> - μ)<sup>2</sup> = 0<br/>"
        "Multiplying through by 2(σ<sup>2</sup>)<sup>2</sup> / <i>n</i> yields:<br/>"
        "<b>σ̂<sup>2</sup><sub>MLE</sub> = (1/<i>n</i>) ∑<sub>i=1</sub><sup>n</sup> (<i>X</i><sub>i</sub> - μ̂)<sup>2</sup></b>",
        styles["equation_box"]
    ))

    story.append(Spacer(1, 6))

    # SECTION 3
    story.append(Paragraph("3. Loss Function Convexity & Gradient Analysis", styles["h1_custom"]))

    story.append(Paragraph("3.1 Ridge Regression Objective & Strict Convexity", styles["h2_custom"]))
    story.append(Paragraph(
        "In linear regression with <i>L</i><sub>2</sub> regularization (Ridge regression), we define the empirical risk objective over training dataset {(<b>x</b><sub>i</sub>, <i>y</i><sub>i</sub>)}<sub>i=1</sub><sup>n</sup> as:",
        styles["body_custom"]
    ))
    story.append(Paragraph(
        "<i>J</i>(<b>w</b>) = (1 / 2<i>n</i>) ∑<sub>i=1</sub><sup>n</sup> (<b>w</b><sup>T</sup> <b>x</b><sub>i</sub> - <i>y</i><sub>i</sub>)<sup>2</sup> + (λ / 2) ‖<b>w</b>‖<sub>2</sub><sup>2</sup>",
        styles["equation_box"]
    ))
    story.append(Paragraph(
        "To establish strict convexity, we compute the second partial derivatives (Hessian matrix ∇<sup>2</sup> <i>J</i>(<b>w</b>)):",
        styles["body_custom"]
    ))
    story.append(Paragraph(
        "∇<sup>2</sup> <i>J</i>(<b>w</b>) = (1/<i>n</i>) ∑<sub>i=1</sub><sup>n</sup> <b>x</b><sub>i</sub> <b>x</b><sub>i</sub><sup>T</sup> + λ <b>I</b>",
        styles["equation_box"]
    ))
    story.append(Paragraph(
        "<b>Proof of Positive Definiteness:</b><br/>"
        "For any non-zero vector <b>v</b> ∈ ℝ<sup>D</sup>:<br/>"
        "<b>v</b><sup>T</sup> (∇<sup>2</sup> <i>J</i>(<b>w</b>)) <b>v</b> = (1/<i>n</i>) ∑<sub>i=1</sub><sup>n</sup> (<b>v</b><sup>T</sup> <b>x</b><sub>i</sub>)<sup>2</sup> + λ ‖<b>v</b>‖<sub>2</sub><sup>2</sup>.<br/>"
        "Since (<b>v</b><sup>T</sup> <b>x</b><sub>i</sub>)<sup>2</sup> ≥ 0 and λ ‖<b>v</b>‖<sub>2</sub><sup>2</sup> &gt; 0 for any regularizer λ &gt; 0, "
        "we have <b>v</b><sup>T</sup> (∇<sup>2</sup> <i>J</i>(<b>w</b>)) <b>v</b> &gt; 0. Thus, ∇<sup>2</sup> <i>J</i>(<b>w</b>) ≻ 0 (strictly positive definite), "
        "which proves that <i>J</i>(<b>w</b>) is strictly convex and possesses a unique global minimum.",
        styles["body_custom"]
    ))

    story.append(Paragraph("3.2 Gradient Derivation & Weight Decay Interpretation", styles["h2_custom"]))
    story.append(Paragraph(
        "Computing the analytical gradient of <i>J</i>(<b>w</b>) with respect to weight vector <b>w</b>:",
        styles["body_custom"]
    ))
    story.append(Paragraph(
        "∇<sub>w</sub> <i>J</i>(<b>w</b>) = (1/<i>n</i>) ∑<sub>i=1</sub><sup>n</sup> (<b>w</b><sup>T</sup> <b>x</b><sub>i</sub> - <i>y</i><sub>i</sub>) <b>x</b><sub>i</sub> + λ <b>w</b>",
        styles["equation_box"]
    ))
    story.append(Paragraph(
        "The gradient descent update rule with step size (learning rate) η &gt; 0 is:",
        styles["body_custom"]
    ))
    story.append(Paragraph(
        "<b>w</b><sup>(t+1)</sup> ← <b>w</b><sup>(t)</sup> - η ∇<sub>w</sub> <i>J</i>(<b>w</b><sup>(t)</sup>)<br/>"
        "= <b>w</b><sup>(t)</sup> - η [ (1/<i>n</i>) ∑<sub>i=1</sub><sup>n</sup> (<b>w</b><sup>(t)T</sup> <b>x</b><sub>i</sub> - <i>y</i><sub>i</sub>) <b>x</b><sub>i</sub> + λ <b>w</b><sup>(t)</sup> ]<br/>"
        "= <b>(1 - ηλ) <b>w</b><sup>(t)</sup> - (η / <i>n</i>) ∑<sub>i=1</sub><sup>n</sup> (<b>w</b><sup>(t)T</sup> <b>x</b><sub>i</sub> - <i>y</i><sub>i</sub>) <b>x</b><sub>i</sub></b>",
        styles["equation_box"]
    ))
    story.append(Paragraph(
        "<b>Weight Decay Interpretation:</b> The derivation confirms that <i>L</i><sub>2</sub> regularization is mathematically equivalent to <b>weight decay</b>. "
        "At each update step, prior to adjusting along the empirical residual error vector, the parameter vector is multiplied by a shrinkage factor of (1 - ηλ) ∈ (0, 1). "
        "This shrinks weights with small gradient signal toward zero, curbing model capacity and preventing overfitting.",
        styles["body_custom"]
    ))

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    doc.build(story)
    print(f"Created dedicated PDF: {OUTPUT} ({OUTPUT.stat().st_size:,} bytes)")


if __name__ == "__main__":
    build_pdf()
