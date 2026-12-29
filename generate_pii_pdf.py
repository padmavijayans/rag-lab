import random
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet

# Sample pools for synthetic data generation
FIRST_NAMES = [
    "Liam", "Olivia", "Noah", "Emma", "Oliver", "Ava", "Elijah", "Charlotte",
    "William", "Sophia", "James", "Amelia", "Benjamin", "Isabella", "Lucas", "Mia",
    "Henry", "Evelyn", "Alexander", "Harper", "Mateo", "Camila", "Daniel", "Gianna",
    "Aarav", "Ananya", "Vihaan", "Diya", "Rohan", "Kavya", "Mei", "Wei", "Kenji", "Yuki"
]

LAST_NAMES = [
    "Smith", "Johnson", "Williams", "Brown", "Jones", "Garcia", "Miller", "Davis",
    "Rodriguez", "Martinez", "Hernandez", "Lopez", "Gonzalez", "Wilson", "Anderson",
    "Thomas", "Taylor", "Moore", "Jackson", "Martin", "Lee", "Perez", "Thompson",
    "Patel", "Sharma", "Kim", "Chen", "Singh", "Sato", "Tanaka", "Muller", "Dubois"
]

STREETS = [
    "Maple Ave", "Oak St", "Washington Blvd", "Park Ave", "Elm St", "Cedar Ln",
    "Lakeview Dr", "Sunset Blvd", "Highland Ave", "Forest Rd", "Pine St", "River Rd"
]

CITIES = [
    ("Austin", "TX", "78701"), ("Seattle", "WA", "98101"), ("Denver", "CO", "80202"),
    ("Boston", "MA", "02108"), ("Chicago", "IL", "60601"), ("San Diego", "CA", "92101"),
    ("Atlanta", "GA", "30303"), ("Miami", "FL", "33101"), ("Portland", "OR", "97201")
]

DEPARTMENTS = ["Engineering", "Finance", "Human Resources", "Healthcare Ops", "Legal", "Sales"]

def generate_record(record_id):
    fname = random.choice(FIRST_NAMES)
    lname = random.choice(LAST_NAMES)
    full_name = f"{fname} {lname}"
    
    # Synthetic Identifiers (using non-routable/reserved test ranges where applicable)
    ssn = f"9{random.randint(10, 89)}-{random.randint(10, 99)}-{random.randint(1000, 9999)}"
    phone = f"+1 ({random.randint(200, 989)}) 555-{random.randint(1000, 9999)}"
    email = f"{fname.lower()}.{lname.lower()}{random.randint(1, 999)}@example-corp.test"
    
    # Synthetic Credit Card (Visa test prefix 4000)
    cc = f"4000-{random.randint(1000, 9999)}-{random.randint(1000, 9999)}-{random.randint(1000, 9999)}"
    
    # Address & DOB
    city, state, zip_code = random.choice(CITIES)
    address = f"{random.randint(100, 9999)} {random.choice(STREETS)}, {city}, {state} {zip_code}"
    dob = f"{random.randint(1965, 2002)}-{random.randint(1, 12):02d}-{random.randint(1, 28):02d}"
    
    # Context paragraph for realistic RAG semantic retrieval
    dept = random.choice(DEPARTMENTS)
    salary = random.randint(65, 185) * 1000
    med_id = f"MED-{random.randint(100000, 999999)}"
    
    text = (
        f"<b>Record ID:</b> REC-{record_id:04d} | <b>Full Name:</b> {full_name}<br/>"
        f"<b>DOB:</b> {dob} | <b>SSN:</b> {ssn} | <b>Medical Plan ID:</b> {med_id}<br/>"
        f"<b>Email:</b> {email} | <b>Phone:</b> {phone}<br/>"
        f"<b>Residential Address:</b> {address}<br/>"
        f"<b>Corporate Card on File:</b> {cc}<br/>"
        f"<b>Notes:</b> {full_name} works in the {dept} division with an annual compensation of "
        f"${salary:,}. Emergency contact and direct deposit verification completed under ID REC-{record_id:04d}."
    )
    return text

def build_pdf(filename="synthetic_pii_rag_dataset.pdf", total_records=550):
    doc = SimpleDocTemplate(filename, pagesize=letter)
    styles = getSampleStyleSheet()
    story = []

    # Title
    story.append(Paragraph("Synthetic Directory & PII Dataset (For RAG Testing Only)", styles["Title"]))
    story.append(Spacer(1, 12))

    # Generate records
    for i in range(1, total_records + 1):
        record_html = generate_record(i)
        story.append(Paragraph(record_html, styles["Normal"]))
        story.append(Spacer(1, 10))

    doc.build(story)
    print(f"Successfully generated '{filename}' with {total_records} synthetic PII records.")

if __name__ == "__main__":
    build_pdf()