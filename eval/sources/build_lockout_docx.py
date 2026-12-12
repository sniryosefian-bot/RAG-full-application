"""
Builds eval/sample_kb/account-lockout.docx: a Hebrew page whose error code
(AUTH-7731) appears only in the screenshot, to test image reading.

    python eval/sources/build_lockout_docx.py
"""

from pathlib import Path

from docx import Document
from docx.shared import Inches

HERE = Path(__file__).parent

doc = Document()
doc.add_heading("נעילת חשבון במערכת ההזדהות", level=0)
doc.add_heading("זיהוי התקלה", level=1)
doc.add_paragraph("אם בזמן ההתחברות מופיעה ההודעה הבאה, החשבון שלך ננעל:")
doc.add_picture(str(HERE / "auth-error-dialog.png"), width=Inches(5))
doc.add_heading("פתרון", level=1)
doc.add_paragraph("המתינו 15 דקות. הנעילה משתחררת אוטומטית.", style="List Number")
doc.add_paragraph("אם הנעילה לא השתחררה, התקשרו למוקד התמיכה בשלוחה 4400 ובקשו שחרור חשבון.", style="List Number")
doc.add_paragraph("לאחר השחרור, החליפו סיסמה בפורטל password.corp.local.", style="List Number")
doc.save(HERE.parent / "sample_kb" / "account-lockout.docx")
