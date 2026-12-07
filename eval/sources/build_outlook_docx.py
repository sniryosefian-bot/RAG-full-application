"""Builds eval/sample_kb/outlook.docx (a Word fixture with Hebrew headings, lists and a table)."""

from pathlib import Path

from docx import Document

OUT = Path(__file__).resolve().parent.parent / "sample_kb" / "outlook.docx"

doc = Document()
doc.add_heading("Outlook ודואר אלקטרוני", level=0)
doc.add_paragraph("מסמך זה מרכז תקלות נפוצות ב-Outlook ובתיבות הדואר הארגוניות.")

doc.add_heading("Outlook נתקע במסך הפתיחה", level=1)
doc.add_paragraph('אם Outlook נתקע על "Loading Profile" או "Processing":')
for step in [
    "סגרו את Outlook. אם הוא לא נסגר, סיימו את התהליך OUTLOOK.EXE במנהל המשימות.",
    "הפעילו את Outlook במצב בטוח: לחצו Win+R והקלידו outlook.exe /safe",
    "אם Outlook נפתח במצב בטוח, אחד התוספים (Add-ins) גורם לבעיה. היכנסו ל-File > Options > Add-ins ובטלו את התוספים אחד-אחד.",
    "אם Outlook לא נפתח גם במצב בטוח, יש לבנות מחדש את קובץ הנתונים – ראו הסעיף הבא.",
]:
    doc.add_paragraph(step, style="List Number")

doc.add_heading("בנייה מחדש של קובץ OST", level=1)
doc.add_paragraph(
    "סגרו את Outlook, ומחקו את הקובץ שנמצא בתיקייה %localappdata%\\Microsoft\\Outlook וסיומתו .ost. "
    "בפתיחה הבאה Outlook יוריד מחדש את כל הדואר מהשרת. התהליך עשוי להימשך כמה שעות בתיבה גדולה."
)

doc.add_heading("תיבת דואר מלאה", level=1)
doc.add_paragraph(
    "גודל תיבת הדואר מוגבל ל-50GB. כשהתיבה מגיעה ל-49GB נשלחת התראה, וב-50GB לא ניתן לשלוח הודעות. "
    "לפינוי מקום: רוקנו את תיקיית Deleted Items, ומחקו הודעות עם קבצים מצורפים גדולים. "
    "ניתן לסנן לפי גודל בחיפוש: size:>10MB. הודעות ישנות מ-3 שנים עוברות אוטומטית לארכיון המקוון (Online Archive)."
)

doc.add_heading("מגבלות שליחה", level=1)
table = doc.add_table(rows=1, cols=2)
table.rows[0].cells[0].text = "מגבלה"
table.rows[0].cells[1].text = "ערך"
for limit, value in [
    ("גודל קובץ מצורף מרבי", "25MB"),
    ("מספר נמענים בהודעה אחת", "500"),
    ("העברה אוטומטית לכתובת חיצונית", "חסומה"),
]:
    row = table.add_row().cells
    row[0].text, row[1].text = limit, value
doc.add_paragraph("לשליחת קבצים גדולים מ-25MB השתמשו בקישור שיתוף מ-OneDrive.")

doc.save(OUT)
print(f"Wrote {OUT}")
