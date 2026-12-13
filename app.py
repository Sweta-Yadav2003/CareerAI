import streamlit as st
import re
from io import BytesIO
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import textwrap

from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib import colors
from reportlab.lib.units import inch
from xml.sax.saxutils import escape

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="CareerAI",
    page_icon="🎯",
    layout="wide"
)
# --------------------------------------------------
# CAREERAI PROFESSIONAL VISUAL THEME
# --------------------------------------------------

st.markdown("""
<style>

/* Main application */
.stApp {
    background-color: #F7F6FA;
    color: #302B38;
}

/* Content spacing */
.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1250px;
}
/* Beautiful Headings */
h1, .stMarkdown h1 {
    color: #60358A !important;
    font-weight: 800 !important;
}

h2, .stMarkdown h2 {
    color: #70449A !important;
    font-weight: 750 !important;
}

h3, .stMarkdown h3 {
    color: #8056A6 !important;
    font-weight: 700 !important;
}

h4, .stMarkdown h4 {
    color: #906CB3 !important;
    font-weight: 700 !important;
}

/* Readable application text */
p, label, li,
[data-testid="stMarkdownContainer"],
[data-testid="stText"] {
    color: #40364A !important;
    line-height: 1.65 !important;
}
/* Fix Extracted Resume Heading Visibility */
div[data-testid="stMarkdownContainer"] h1,
div[data-testid="stMarkdownContainer"] h2,
div[data-testid="stMarkdownContainer"] h3,
div[data-testid="stMarkdownContainer"] h4 {
    color: #70449A !important;
    -webkit-text-fill-color: #70449A !important;
}

/* Keep heading colour consistent on hover */
div[data-testid="stMarkdownContainer"] h1:hover,
div[data-testid="stMarkdownContainer"] h2:hover,
div[data-testid="stMarkdownContainer"] h3:hover,
div[data-testid="stMarkdownContainer"] h4:hover {
    color: #70449A !important;
    -webkit-text-fill-color: #70449A !important;
}

/* Buttons */
.stButton > button,
.stDownloadButton > button {
    background: #79619C !important;
    color: #FFFFFF !important;
    border: 1px solid #79619C !important;
    border-radius: 9px !important;
    font-weight: 650 !important;
    padding: 0.55rem 1.2rem !important;
}

.stButton > button:hover,
.stDownloadButton > button:hover {
    background: #5F497F !important;
    border-color: #5F497F !important;
    color: #FFFFFF !important;
}

.stButton > button:focus,
.stDownloadButton > button:focus {
    box-shadow: 0 0 0 3px #D9CBEA !important;
    outline: none !important;
}

/* Text inputs */
.stTextInput input,
.stTextArea textarea,
div[data-baseweb="input"] input {
    background-color: #FFFFFF !important;
    color: #302B38 !important;
    -webkit-text-fill-color: #302B38 !important;
    border: 1px solid #D8CEE5 !important;
    border-radius: 9px !important;
    caret-color: #79619C !important;
}

/* Text area */
div[data-testid="stTextArea"] textarea {
    background-color: #FFFFFF !important;
    color: #302B38 !important;
    -webkit-text-fill-color: #302B38 !important;
    border: 1px solid #CFC2DF !important;
    border-radius: 9px !important;
    padding: 12px !important;
}

.stTextArea textarea::placeholder,
.stTextInput input::placeholder {
    color: #81798A !important;
    -webkit-text-fill-color: #81798A !important;
}

.stTextArea textarea:focus,
.stTextInput input:focus {
    border: 2px solid #9278B4 !important;
    background-color: #FFFFFF !important;
}

/* Select boxes */
div[data-baseweb="select"] > div {
    background-color: #FFFFFF !important;
    color: #302B38 !important;
    border-color: #D8CEE5 !important;
    border-radius: 9px !important;
}

div[data-baseweb="select"] span {
    color: #302B38 !important;
}

/* Dropdown menus */
div[data-baseweb="popover"],
ul[data-testid="stSelectboxVirtualDropdown"] {
    background-color: #FFFFFF !important;
}

div[data-baseweb="popover"] li {
    color: #302B38 !important;
}

/* Metrics and cards */
div[data-testid="stMetric"],
div[data-testid="stExpander"] {
    background-color: #FFFFFF !important;
    border: 1px solid #E5DFEC !important;
    border-radius: 12px !important;
}

/* Metric labels and values */
div[data-testid="stMetricLabel"],
div[data-testid="stMetricValue"] {
    color: #514366 !important;
}

div[data-testid="stMetricValue"] {
    font-weight: 750 !important;
}

/* Expander headings */
div[data-testid="stExpander"] summary,
div[data-testid="stExpander"] summary p {
    color: #514366 !important;
    font-weight: 650 !important;
}

/* Tabs */
button[data-baseweb="tab"],
button[data-baseweb="tab"] p {
    color: #514366 !important;
    font-weight: 650 !important;
}

button[data-baseweb="tab"][aria-selected="true"],
button[data-baseweb="tab"][aria-selected="true"] p {
    color: #79619C !important;
}

/* Checkbox and radio controls */
div[data-testid="stCheckbox"] label,
div[data-testid="stRadio"] label {
    color: #302B38 !important;
}

div[data-testid="stCheckbox"] input,
div[data-testid="stRadio"] input {
    accent-color: #79619C !important;
}

/* Progress bars */
div[data-testid="stProgressBar"] > div > div {
    background-color: #79619C !important;
}

/* File uploader */
div[data-testid="stFileUploader"] {
    background-color: #FFFFFF !important;
    border: 1px dashed #B9A7D0 !important;
    border-radius: 12px !important;
    padding: 12px !important;
}

div[data-testid="stFileUploader"] p,
div[data-testid="stFileUploader"] span {
    color: #403451 !important;
}

/* Lavender Success and Alert Boxes */
div[data-testid="stAlert"] {
    background-color: #EDE5F6 !important;
    border: 1px solid #CBB9DF !important;
    border-radius: 12px !important;
    color: #403451 !important;
}

div[data-testid="stAlert"] p,
div[data-testid="stAlert"] span {
    color: #403451 !important;
}

div[data-testid="stAlert"] svg {
    color: #7952A9 !important;
    fill: #7952A9 !important;
}

/* Dataframes */
div[data-testid="stDataFrame"] {
    border: 1px solid #E5DFEC !important;
    border-radius: 10px !important;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background-color: #F0ECF6 !important;
}

section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] label {
    color: #302B38 !important;
}

/* Captions */
.stCaption,
div[data-testid="stCaptionContainer"] {
    color: #71697C !important;
}

/* Separators */
hr {
    border-color: #E3DCEB !important;
}

/* Footer */
.careerai-footer {
    background-color: #403451;
    color: #FFFFFF;
    padding: 25px;
    border-radius: 14px;
    text-align: center;
    margin-top: 40px;
}

.careerai-footer h3 {
    color: #E6DDF1 !important;
}

.careerai-footer p {
    color: #F1EDF5 !important;
    margin-bottom: 5px;
}

/* Checkbox Styling */

div[data-testid="stCheckbox"] label span[data-testid="stCheckboxWidget"] {
    border-color: #8965AD !important;
}

div[data-testid="stCheckbox"] input:checked + div {
    background-color: #8965AD !important;
    border-color: #8965AD !important;
}

div[data-testid="stCheckbox"] input:checked + div svg {
    color: white !important;
}

div[data-testid="stCheckbox"] label {
    color: #403451 !important;
}

/* =====================================
   CAREERAI PDF UPLOAD - PURPLE THEME
   ===================================== */

/* Main upload container */
[data-testid="stFileUploader"] {
    background: #EDE5F6 !important;
    border: 2px solid #CBB9DF !important;
    border-radius: 14px !important;
    padding: 15px !important;
}

/* Upload dropzone */
[data-testid="stFileUploaderDropzone"] {
    background: #F7F2FC !important;
    background-color: #F7F2FC !important;
    border: 2px dashed #8965AD !important;
    border-radius: 12px !important;
    color: #403451 !important;
}

/* Text inside upload area */
[data-testid="stFileUploaderDropzone"] * {
    color: #403451 !important;
}

/* Browse files button */
[data-testid="stFileUploaderDropzone"] button {
    background: #70449A !important;
    background-color: #70449A !important;
    color: white !important;
    border: 1px solid #70449A !important;
    border-radius: 8px !important;
    font-weight: 600 !important;
}

/* Browse button hover */
[data-testid="stFileUploaderDropzone"] button:hover {
    background: #60358A !important;
    color: white !important;
}
/* =====================================
   CAREERAI - UPLOADED PDF DISPLAY FIX
   ===================================== */

div[data-testid="stFileUploader"] [data-testid="stFileUploaderFile"],
div[data-testid="stFileUploader"] button[data-testid="stFileUploaderFile"] {
    background: #EDE5F6 !important;
    background-color: #EDE5F6 !important;
    border: 1px solid #CBB9DF !important;
    border-radius: 10px !important;
    color: #403451 !important;
    -webkit-text-fill-color: #403451 !important;
    box-shadow: none !important;
}

/* Streamlit 1.67 - Uploaded Filename Color */
[data-testid="stFileUploaderFileName"],
[data-testid="stFileUploaderFileName"] *,
[data-testid="stFileUploaderFile"] [data-testid="stFileUploaderFileName"] {
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
    opacity: 1 !important;
}

/* Keep PDF icon purple */
div[data-testid="stFileUploader"] [data-testid="stFileUploaderFile"] svg {
    color: #70449A !important;
    fill: #70449A !important;
}

/* Remove button */
div[data-testid="stFileUploader"] [data-testid="stFileUploaderFile"] button {
    background-color: #DCCCEB !important;
    color: #60358A !important;
    border: 1px solid #CBB9DF !important;
    border-radius: 7px !important;
}

/* Uploaded PDF - Inner File Display */

div[data-testid="stFileUploader"] section {
    background-color: #EDE5F6 !important;
    border-radius: 10px !important;
}

/* Uploaded file row */
div[data-testid="stFileUploader"] [data-testid="stFileUploaderFile"] {
    background-color: #EDE5F6 !important;
    border: 1px solid #CBB9DF !important;
    border-radius: 10px !important;
    padding: 12px !important;
}

/* Uploaded PDF Filename - Force Lavender Theme */
div[data-testid="stFileUploader"] [data-testid="stFileUploaderFile"],
div[data-testid="stFileUploader"] [data-testid="stFileUploaderFile"] div,
div[data-testid="stFileUploader"] [data-testid="stFileUploaderFile"] span,
div[data-testid="stFileUploader"] [data-testid="stFileUploaderFile"] small,
div[data-testid="stFileUploader"] [data-testid="stFileUploaderFile"] p,
div[data-testid="stFileUploader"] [data-testid="stFileUploaderFile"] a {
    color: #403451 !important;
    -webkit-text-fill-color: #403451 !important;
    opacity: 1 !important;
}

/* PDF icon */
div[data-testid="stFileUploader"] [data-testid="stFileUploaderFile"] svg {
    color: #70449A !important;
}

/* Remove file button */
div[data-testid="stFileUploader"] [data-testid="stFileUploaderFile"] button {
    background-color: #DCCCEB !important;
    color: #60358A !important;
    border: 1px solid #CBB9DF !important;
    border-radius: 7px !important;
}

/* Recommended Job Role Expander Headings */
div[data-testid="stExpander"] summary,
div[data-testid="stExpander"] summary p,
div[data-testid="stExpander"] summary span {
    color: #60358A !important;
    -webkit-text-fill-color: #60358A !important;
    font-weight: 600 !important;
}

div[data-testid="stExpander"] summary:hover,
div[data-testid="stExpander"] summary:hover p,
div[data-testid="stExpander"] summary:hover span {
    color: #60358A !important;
    -webkit-text-fill-color: #60358A !important;
}

/* Expander Content */
div[data-testid="stExpander"] [data-testid="stExpanderDetails"] {
    background-color: #F7F2FC !important;
    color: #403451 !important;
}

div[data-testid="stExpander"] [data-testid="stExpanderDetails"] p {
    color: #403451 !important;
}
/* Hide Streamlit's default uploaded file chip */
[data-testid="stFileUploaderFile"],
.stFileUploaderFile {
    display: none !important;
}

/* CareerAI custom uploaded filename */
.careerai-uploaded-file {
    background-color: #403451;
    color: #FFFFFF !important;
    border: 1px solid #79619C;
    border-radius: 10px;
    padding: 12px 16px;
    margin-top: 8px;
    font-size: 14px;
    font-weight: 600;
}

.careerai-uploaded-file span {
    color: #FFFFFF !important;
}

/* White text on purple buttons */

.stButton > button,
.stDownloadButton > button,
.stLinkButton > a {
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
}

/* Keep white text on hover and focus */

.stButton > button:hover,
.stDownloadButton > button:hover,
.stLinkButton > a:hover,
.stButton > button:focus,
.stDownloadButton > button:focus,
.stLinkButton > a:focus {
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
}
/* White text for file uploader button */

.stFileUploader button {
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
}

.stFileUploader button:hover,
.stFileUploader button:focus {
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
}
</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# SKILL DATABASE
# --------------------------------------------------
SKILL_DATABASE = [
    # COMPUTER SCIENCE AND IT
    "Python", "Java", "C", "C++", "JavaScript",
    "HTML", "CSS", "PHP", "SQL", "MySQL",
    "MongoDB", "PostgreSQL", "Machine Learning",
    "Deep Learning", "Artificial Intelligence",
    "Data Science", "Pandas", "NumPy",
    "Scikit-learn", "TensorFlow", "PyTorch",
    "NLP", "Natural Language Processing",
    "Computer Vision", "Git", "GitHub", "Docker",
    "Linux", "AWS", "Azure", "Flask", "Django",
    "Streamlit", "React", "Node.js",
    "Data Structures", "Algorithms", "OOP",
    "Operating Systems", "DBMS", "Cybersecurity",
    "Cloud Computing", "Software Testing",
    "Software Development", "Networking",

    # BUSINESS AND MANAGEMENT
    "Business Management", "Business Development",
    "Business Analysis", "Strategic Planning",
    "Project Management", "Operations Management",
    "Market Research", "Business Strategy",
    "Decision Making", "Leadership",
    "Team Management", "Teamwork",
    "Problem Solving", "Communication",
    "Negotiation", "Negotiation Skills",
    "Customer Relationship Management",
    "Client Relationship Management",
    "Customer Service", "Sales",
    "Sales Management", "Business Planning",
    "Risk Management", "Entrepreneurship",

    # MARKETING
    "Marketing", "Digital Marketing",
    "Social Media Marketing", "Content Marketing",
    "Email Marketing", "SEO", "SEM",
    "Brand Management", "Advertising",
    "Market Analysis", "Consumer Behaviour",
    "Public Relations", "Lead Generation",
    "Marketing Strategy", "Campaign Management",

    # FINANCE AND ACCOUNTING
    "Finance", "Financial Analysis",
    "Financial Management", "Accounting",
    "Financial Accounting", "Management Accounting",
    "Cost Accounting", "Taxation",
    "Auditing", "Budgeting", "Financial Reporting",
    "Investment Analysis", "Corporate Finance",
    "Banking", "Financial Modelling",
    "Risk Analysis", "Tally", "GST",

    # HUMAN RESOURCES
    "Human Resource Management", "HR Management",
    "Recruitment", "Talent Acquisition",
    "Employee Relations", "Payroll Management",
    "Training and Development",
    "Performance Management", "HR Analytics",
    "Organizational Behaviour",

    # DATA AND OFFICE TOOLS
    "Excel", "Advanced Excel", "Power BI",
    "Tableau", "Microsoft Office", "PowerPoint",
    "Data Analysis", "Data Visualization",
    "Statistical Analysis", "Reporting",
    "Google Analytics",

    # EDUCATION AND RESEARCH
    "Teaching", "Lesson Planning",
    "Classroom Management", "Curriculum Development",
    "Educational Technology", "Academic Research",
    "Research Methodology", "Scientific Research",
    "Data Collection", "Data Interpretation",

    # SCIENCE AND HEALTHCARE
    "Biology", "Chemistry", "Physics",
    "Microbiology", "Biotechnology",
    "Laboratory Techniques", "Clinical Research",
    "Healthcare Management", "Medical Records",
    "Quality Control", "Quality Assurance",

    # ENGINEERING AND OPERATIONS
    "AutoCAD", "SolidWorks", "MATLAB",
    "Electrical Engineering", "Mechanical Engineering",
    "Civil Engineering", "Circuit Design",
    "Supply Chain Management", "Logistics",
    "Inventory Management", "Procurement",
    "Production Planning", "Process Improvement",

    # GENERAL PROFESSIONAL SKILLS
    "Time Management", "Presentation Skills",
    "Critical Thinking", "Adaptability",
    "Interpersonal Skills", "Writing Skills"
]

# --------------------------------------------------
# JOB ROLE DATABASE
# --------------------------------------------------

JOB_ROLES = {

    # IT AND TECHNOLOGY
    "Python Developer": [
        "Python", "SQL", "Django", "Flask", "OOP"
    ],
    "Data Analyst": [
        "Python", "SQL", "Excel", "Pandas", "Data Visualization"
    ],
    "Machine Learning Engineer": [
        "Python", "Machine Learning", "Deep Learning",
        "Scikit-learn", "TensorFlow", "PyTorch"
    ],
    "Web Developer": [
        "HTML", "CSS", "JavaScript", "PHP", "MySQL"
    ],
    "Java Developer": [
        "Java", "OOP", "SQL", "Data Structures", "Algorithms"
    ],
    "Cybersecurity Analyst": [
        "Cybersecurity", "Networking", "Linux",
        "Operating Systems", "Cloud Computing"
    ],

    # BUSINESS AND MANAGEMENT
    "Business Analyst": [
        "Business Analysis", "Data Analysis",
        "Excel", "Communication", "Problem Solving"
    ],
    "Management Trainee": [
        "Business Management", "Leadership",
        "Communication", "Teamwork", "Problem Solving"
    ],
    "Business Development Executive": [
        "Business Development", "Sales",
        "Negotiation", "Communication", "Market Research"
    ],
    "Operations Manager": [
        "Operations Management", "Project Management",
        "Leadership", "Process Improvement",
        "Supply Chain Management"
    ],

    # MARKETING AND SALES
    "Marketing Executive": [
        "Marketing", "Market Research",
        "Digital Marketing", "Communication",
        "Campaign Management"
    ],
    "Digital Marketing Specialist": [
        "Digital Marketing", "SEO", "SEM",
        "Social Media Marketing", "Google Analytics"
    ],
    "Brand Manager": [
        "Brand Management", "Marketing Strategy",
        "Market Research", "Advertising",
        "Consumer Behaviour"
    ],
    "Sales Executive": [
        "Sales", "Communication", "Negotiation",
        "Customer Service", "Lead Generation"
    ],

    # FINANCE AND COMMERCE
    "Financial Analyst": [
        "Financial Analysis", "Excel",
        "Financial Modelling", "Accounting",
        "Financial Reporting"
    ],
    "Accountant": [
        "Accounting", "Financial Accounting",
        "Taxation", "Auditing", "Tally"
    ],
    "Banking Executive": [
        "Banking", "Finance", "Customer Service",
        "Communication", "Financial Analysis"
    ],
    "Finance Executive": [
        "Finance", "Financial Management",
        "Budgeting", "Accounting", "Excel"
    ],

    # HUMAN RESOURCES
    "HR Executive": [
        "Human Resource Management", "Recruitment",
        "Employee Relations", "Communication",
        "Payroll Management"
    ],
    "Talent Acquisition Specialist": [
        "Talent Acquisition", "Recruitment",
        "Communication", "Interpersonal Skills",
        "Human Resource Management"
    ],
    "HR Analyst": [
        "HR Analytics", "Excel",
        "Data Analysis", "HR Management",
        "Performance Management"
    ],

    # EDUCATION AND RESEARCH
    "School Teacher": [
        "Teaching", "Lesson Planning",
        "Classroom Management", "Communication",
        "Curriculum Development"
    ],
    "Academic Coordinator": [
        "Teaching", "Academic Research",
        "Communication", "Leadership",
        "Classroom Management"
    ],
    "Research Assistant": [
        "Academic Research", "Research Methodology",
        "Data Collection", "Data Analysis",
        "Data Interpretation"
    ],

    # SCIENCE AND HEALTHCARE
    "Laboratory Assistant": [
        "Laboratory Techniques", "Biology",
        "Chemistry", "Quality Control",
        "Data Collection"
    ],
    "Clinical Research Assistant": [
        "Clinical Research", "Biology",
        "Research Methodology", "Data Collection",
        "Scientific Research"
    ],
    "Healthcare Administrator": [
        "Healthcare Management", "Communication",
        "Project Management", "Medical Records",
        "Operations Management"
    ],

    # ENGINEERING AND OPERATIONS
    "Civil Design Engineer": [
        "Civil Engineering", "AutoCAD",
        "Project Management", "Quality Assurance"
    ],
    "Mechanical Design Engineer": [
        "Mechanical Engineering", "SolidWorks",
        "AutoCAD", "Quality Control"
    ],
    "Supply Chain Analyst": [
        "Supply Chain Management", "Excel",
        "Data Analysis", "Logistics",
        "Inventory Management"
    ],
    "Quality Assurance Analyst": [
        "Quality Assurance", "Quality Control",
        "Problem Solving", "Data Analysis",
        "Process Improvement"
    ]
}



# --------------------------------------------------
# RESUME IMPROVEMENT DATABASE
# --------------------------------------------------

SECTION_KEYWORDS = {

    "Contact Information": [
        "email", "phone", "mobile", "linkedin",
        "github", "contact", "address"
    ],

    "Professional Summary / Objective": [
        "summary", "objective", "profile",
        "career objective", "professional summary",
        "about me"
    ],

    "Education": [
        "education", "academic qualification",
        "qualification", "degree", "university",
        "school", "college"
    ],

    "Skills": [
        "skills", "technical skills",
        "professional skills", "soft skills",
        "key skills", "core competencies",
        "computer skills", "management skills"
    ],

    "Projects / Research / Practical Work": [
        "projects", "academic projects",
        "personal projects", "project",
        "research", "case study",
        "practical work", "assignments"
    ],

    "Experience / Internship": [
        "experience", "internship", "employment",
        "work experience", "professional experience",
        "work history", "intern"
    ],

    "Certifications / Training": [
        "certifications", "certificates",
        "courses", "professional certification",
        "training", "workshop"
    ],

    "Achievements / Awards": [
        "achievements", "awards",
        "accomplishments", "honors",
        "recognition"
    ],

    "Leadership / Activities": [
        "leadership", "extracurricular activities",
        "volunteer", "volunteering",
        "student activities", "responsibilities"
    ],

    "Languages": [
        "languages", "language proficiency",
        "linguistic skills"
    ]
}


# --------------------------------------------------
# HELPER FUNCTIONS
# --------------------------------------------------
# --------------------------------------------------
# SKILL ALIASES
# --------------------------------------------------

SKILL_ALIASES = {

    "Machine Learning": ["ML"],
    "Artificial Intelligence": ["AI"],
    "JavaScript": ["JS"],
    "PostgreSQL": ["Postgres"],
    "Scikit-learn": ["Scikit Learn", "sklearn"],
    "Node.js": ["NodeJS"],

    "Customer Relationship Management": ["CRM"],
    "Human Resource Management": [
        "HRM", "Human Resources Management"
    ],

    "Financial Modelling": ["Financial Modeling"],
    "Consumer Behaviour": ["Consumer Behavior"],
    "Data Visualization": ["Data Visualisation"],

    "Excel": ["MS Excel", "Microsoft Excel"],
    "PowerPoint": ["MS PowerPoint", "Microsoft PowerPoint"],
    "Power BI": ["Microsoft Power BI"],

    "Teamwork": ["Team Work"]
}
# --------------------------------------------------
# SKILL EXTRACTION
# --------------------------------------------------

def extract_skills(text):

    found_skills = []

    # Normalize resume or job description text
    text = re.sub(r"\s+", " ", str(text)).strip()

    for skill in SKILL_DATABASE:

        skill_variations = [skill]

        if skill in SKILL_ALIASES:
            skill_variations.extend(
                SKILL_ALIASES[skill]
            )

        for variation in skill_variations:

            pattern = (
                r"(?<!\w)"
                + re.escape(variation.strip())
                + r"(?!\w)"
            )

            if re.search(
                pattern,
                text,
                re.IGNORECASE
            ):

                found_skills.append(skill)
                break

    return found_skills


def extract_resume_text(uploaded_file):

    pdf_reader = PdfReader(BytesIO(uploaded_file.getvalue()))

    extracted_text = ""

    for page in pdf_reader.pages:

        page_text = page.extract_text()

        if page_text:
            extracted_text += page_text + "\n"

    return extracted_text


def calculate_similarity(resume_text, job_description):

    try:

        vectorizer = TfidfVectorizer(stop_words="english")

        vectors = vectorizer.fit_transform(
            [resume_text, job_description]
        )

        similarity = cosine_similarity(
            vectors[0:1],
            vectors[1:2]
        )[0][0]

        return round(similarity * 100, 2)

    except ValueError:

        return 0

# --------------------------------------------------
# EDUCATION AND EXPERIENCE KEYWORDS
# --------------------------------------------------

# --------------------------------------------------
# EDUCATION SPECIALIZATION KEYWORDS
# --------------------------------------------------

EDUCATION_KEYWORDS = {

    "IT": [
        "MCA", "BCA", "computer science",
        "computer applications",
        "information technology",
        "software engineering",
        "B.Tech Computer Science"
    ],

    "FINANCE": [
        "MBA Finance", "MBA in Finance",
        "B.Com", "Bachelor of Commerce",
        "M.Com", "Master of Commerce",
        "chartered accountant",
        "financial management"
    ],

    "BUSINESS": [
        "MBA", "BBA", "business administration",
        "management studies",
        "business management"
    ],

    "MARKETING": [
        "MBA Marketing", "MBA in Marketing",
        "BBA Marketing", "marketing management"
    ],

    "HR": [
        "MBA HR", "MBA in HR",
        "human resource management",
        "personnel management"
    ],

    "EDUCATION": [
        "B.Ed", "M.Ed",
        "bachelor of education",
        "master of education"
    ],

    "SCIENCE": [
        "biology", "chemistry",
        "biotechnology", "microbiology",
        "life sciences"
    ],

    "ENGINEERING": [
        "civil engineering",
        "mechanical engineering",
        "electrical engineering",
        "B.Tech", "B.E."
    ]
}

# --------------------------------------------------
# JOB ROLE DOMAINS
# --------------------------------------------------

ROLE_DOMAINS = {

    # IT
    "Python Developer": "IT",
    "Data Analyst": "IT",
    "Machine Learning Engineer": "IT",
    "Web Developer": "IT",
    "Java Developer": "IT",
    "Cybersecurity Analyst": "IT",

    # Business
    "Business Analyst": "BUSINESS",
    "Management Trainee": "BUSINESS",
    "Business Development Executive": "BUSINESS",
    "Operations Manager": "BUSINESS",
    "Supply Chain Analyst": "BUSINESS",

    # Marketing
    "Marketing Executive": "MARKETING",
    "Digital Marketing Specialist": "MARKETING",
    "Brand Manager": "MARKETING",
    "Sales Executive": "MARKETING",

    # Finance
    "Financial Analyst": "FINANCE",
    "Accountant": "FINANCE",
    "Banking Executive": "FINANCE",
    "Finance Executive": "FINANCE",

    # HR
    "HR Executive": "HR",
    "Talent Acquisition Specialist": "HR",
    "HR Analyst": "HR",

    # Education
    "School Teacher": "EDUCATION",
    "Academic Coordinator": "EDUCATION",
    "Research Assistant": "SCIENCE",

    # Science and healthcare
    "Laboratory Assistant": "SCIENCE",
    "Clinical Research Assistant": "SCIENCE",
    "Healthcare Administrator": "SCIENCE",

    # Engineering
    "Civil Design Engineer": "ENGINEERING",
    "Mechanical Design Engineer": "ENGINEERING",
    "Quality Assurance Analyst": "ENGINEERING"
}
# --------------------------------------------------
# EDUCATION KEYWORDS FOR UNIVERSAL CAREER MATCHING
# --------------------------------------------------

EDUCATION_KEYWORDS = {

    "IT": [
        "mca", "bca", "b.sc computer science",
        "bsc computer science", "computer science",
        "information technology", "b.tech computer science",
        "btech computer science", "software engineering",
        "computer applications", "data science",
        "artificial intelligence", "computer engineering"
    ],

    "BUSINESS": [
        "mba", "bba", "business administration",
        "business management", "management studies",
        "pgdm", "management"
    ],

    "MARKETING": [
        "mba", "bba", "marketing",
        "digital marketing", "advertising",
        "mass communication", "marketing management"
    ],

    "FINANCE": [
        "mba finance", "b.com", "bcom",
        "m.com", "mcom", "commerce",
        "accounting", "finance",
        "financial management", "chartered accountancy"
    ],

    "HR": [
        "mba hr", "human resource management",
        "bba", "mba", "psychology",
        "personnel management", "human resources"
    ],

    "EDUCATION": [
        "b.ed", "bed", "m.ed", "med",
        "education", "teaching",
        "ba", "b.a.", "ma education",
        "teacher training"
    ],

    "SCIENCE": [
        "b.sc", "bsc", "m.sc", "msc",
        "biology", "chemistry", "physics",
        "biotechnology", "microbiology",
        "life sciences", "clinical research",
        "medical laboratory technology"
    ],

    "ENGINEERING": [
        "b.tech", "btech", "m.tech", "mtech",
        "engineering", "civil engineering",
        "mechanical engineering",
        "electrical engineering",
        "electronics engineering"
    ]
}
EXPERIENCE_KEYWORDS = [
    "work experience",
    "professional experience",
    "internship",
    "intern",
    "employment",
    "worked as",
    "previous role",
    "professional background"
]

# --------------------------------------------------
# ACCURATE UNIVERSAL JOB RECOMMENDATION
# --------------------------------------------------

def recommend_job_roles(candidate_skills, resume_text=""):

    recommendations = []
    resume_lower = re.sub(
        r"\s+", " ", str(resume_text)
    ).lower()

    candidate_skills_lower = {
        str(skill).lower() for skill in candidate_skills
    }

    general_skills = {
        "communication",
        "problem solving",
        "teamwork",
        "leadership",
        "interpersonal skills",
        "time management"
    }

    for role, required_skills in JOB_ROLES.items():

        if not required_skills:
            continue

        domain = ROLE_DOMAINS.get(role)
        education_keywords = EDUCATION_KEYWORDS.get(
            domain, []
        )

        education_match = any(
            re.search(
                r"(?<!\w)" + re.escape(keyword.lower()) + r"(?!\w)",
                resume_lower
            )
            for keyword in education_keywords
        )

        matched = [
            skill for skill in required_skills
            if skill.lower() in candidate_skills_lower
        ]

        missing = [
            skill for skill in required_skills
            if skill.lower() not in candidate_skills_lower
        ]

        specific_matched = [
            skill for skill in matched
            if skill.lower() not in general_skills
        ]

        transferable_matched = [
            skill for skill in matched
            if skill.lower() in general_skills
        ]

        if not specific_matched and not education_match:
            continue

        total_skills = len(required_skills)

        specific_required = sum(
            1 for skill in required_skills
            if skill.lower() not in general_skills
        )

        general_required = total_skills - specific_required

        specific_score = (
            len(specific_matched) / max(specific_required, 1)
        ) * 65

        general_score = (
            len(transferable_matched) / max(general_required, 1)
        ) * 10 if general_required else 0

        education_score = 25 if education_match else 0

        compatibility = min(
            specific_score + general_score + education_score,
            100
        )

        recommendations.append({
            "Role": role,
            "Compatibility": round(compatibility, 2),
            "Matched Skills": matched,
            "Missing Skills": missing
        })

    return sorted(
        recommendations,
        key=lambda x: x["Compatibility"],
        reverse=True
    )[:10]


def generate_learning_roadmap(missing_skills):

    roadmap = []

    for skill in missing_skills:

        details = LEARNING_ROADMAP.get(
            skill,
            {
                "topics": f"Learn the fundamentals and practical applications of {skill}",
                "project": f"Build a beginner-level project using {skill}",
                "resource": f"https://www.google.com/search?q=learn+{skill}"
            }
        )

        roadmap.append({
            "Skill": skill,
            "Topics": details["topics"],
            "Project": details["project"],
            "Resource": details["resource"]
        })

    return roadmap


# --------------------------------------------------
# RESUME SECTION ANALYSIS
# --------------------------------------------------

def detect_resume_sections(resume_text):

    text = resume_text.lower()

    found_sections = []
    missing_sections = []

    for section, keywords in SECTION_KEYWORDS.items():

        found = any(
            re.search(
                r"\b" + re.escape(keyword) + r"\b",
                text
            )
            for keyword in keywords
        )

        if found:
            found_sections.append(section)
        else:
            missing_sections.append(section)

    return found_sections, missing_sections


# --------------------------------------------------
# WEAK ACTION WORD ANALYSIS
# --------------------------------------------------

def detect_weak_phrases(text):

    suggestions = []

    for weak, strong in WEAK_PHRASES.items():

        pattern = r"\b" + re.escape(weak) + r"\b"

        if re.search(pattern, text, re.IGNORECASE):

            suggestions.append({
                "Weak Phrase": weak,
                "Suggested Alternative": strong
            })

    return suggestions
    # --------------------------------------------------
# LEARNING ROADMAP DATABASE
# --------------------------------------------------

LEARNING_ROADMAP = {

    "Python": {
        "topics": "Python basics, functions, OOP, file handling and libraries",
        "project": "Build a personal expense tracker",
        "resource": "https://www.learnpython.org/"
    },

    "Java": {
        "topics": "Java syntax, OOP, collections and exception handling",
        "project": "Build a student management system",
        "resource": "https://dev.java/learn/"
    },

    "SQL": {
        "topics": "Queries, joins, subqueries, grouping and database design",
        "project": "Create a student database management system",
        "resource": "https://www.w3schools.com/sql/"
    },

    "Machine Learning": {
        "topics": "Supervised learning, unsupervised learning and model evaluation",
        "project": "Build a house price prediction model",
        "resource": "https://scikit-learn.org/stable/tutorial/"
    },

    "Data Analysis": {
        "topics": "Data cleaning, analysis, visualization and statistics",
        "project": "Analyze a real-world sales dataset",
        "resource": "https://www.kaggle.com/learn"
    },

    "HTML": {
        "topics": "HTML structure, forms, semantic elements and accessibility",
        "project": "Build a personal portfolio webpage",
        "resource": "https://www.w3schools.com/html/"
    },

    "CSS": {
        "topics": "Selectors, layouts, Flexbox, Grid and responsive design",
        "project": "Design a responsive portfolio website",
        "resource": "https://www.w3schools.com/css/"
    },

    "Communication": {
        "topics": "Professional communication, presentation and active listening",
        "project": "Prepare and deliver a professional presentation",
        "resource": "https://www.coursera.org/"
    }
}
# --------------------------------------------------
# WEAK PHRASES DICTIONARY
# --------------------------------------------------

WEAK_PHRASES = {
    "worked on": "Contributed to",
    "worked with": "Collaborated with",
    "responsible for": "Managed",
    "good knowledge of": "Demonstrated knowledge of",
    "familiar with": "Possess practical knowledge of",
    "took part in": "Actively participated in",
    "helped": "Assisted",
    "handled": "Managed",
    "made": "Created",
    "did": "Performed",
    "good at": "Skilled in",
    "know about": "Possess knowledge of",
    "hard working": "Dedicated and committed",
    "fast learner": "Quick to adapt and learn",
    "worked as": "Served as",
    "gave presentations": "Delivered presentations",
    "made reports": "Prepared reports",
    "helped customers": "Assisted customers"
}

# --------------------------------------------------
# RESUME CONTENT IMPROVEMENT
# --------------------------------------------------

def generate_content_suggestions(resume_text):

    suggestions = []

    resume_lower = resume_text.lower()

    word_count = len(resume_text.split())

    if word_count < 100:

        suggestions.append(
            "Your resume contains relatively little information. "
            "Consider adding relevant education, skills, "
            "internships, work experience, academic activities "
            "and achievements."
        )

    # Check for measurable achievements

    if not re.search(
        r"\d+%|\d+\+?|\b\d+\s+(users|projects|months|years|clients|students|employees)\b",
        resume_text,
        re.IGNORECASE
    ):

        suggestions.append(
            "Where appropriate, include measurable results "
            "such as completed projects, clients handled, "
            "sales achieved or other genuine accomplishments. "
            "Do not invent numbers."
        )

    # Check for action-oriented language

    action_verbs = [
        "developed", "implemented", "designed",
        "created", "built", "analyzed", "managed",
        "organized", "coordinated", "conducted",
        "achieved", "improved", "led", "prepared",
        "assisted", "performed", "executed"
    ]

    if not any(
        verb in resume_lower
        for verb in action_verbs
    ):

        suggestions.append(
            "Use strong action verbs such as Managed, "
            "Organized, Conducted, Developed, Prepared "
            "and Achieved to describe your actual work."
        )

    # Check for practical experience

    experience_keywords = [
        "internship", "work experience",
        "professional experience", "employment",
        "training", "volunteer", "freelance"
    ]

    if not any(
        keyword in resume_lower
        for keyword in experience_keywords
    ):

        suggestions.append(
            "If applicable, include internships, training, "
            "volunteer activities, freelance work or "
            "other practical experience."
        )

    # Check for projects or practical work

    project_keywords = [
        "project", "research", "case study",
        "assignment", "portfolio", "practical work"
    ]

    if not any(
        keyword in resume_lower
        for keyword in project_keywords
    ):

        suggestions.append(
            "Consider adding relevant academic projects, "
            "case studies, research work, practical assignments "
            "or professional work samples."
        )

    # General improvement suggestion

    if not suggestions:

        suggestions.append(
            "Your resume contains useful information. "
            "Continue improving it with relevant skills, "
            "specific responsibilities, practical experience "
            "and genuine achievements."
        )

    return suggestions

# --------------------------------------------------
# JOB KEYWORD ALIGNMENT
# --------------------------------------------------

def find_missing_keywords(resume_text, job_description):

    resume_lower = resume_text.lower()
    job_lower = job_description.lower()

    job_skills = extract_skills(job_description)
    resume_skills = extract_skills(resume_text)

    missing_skills = [
        skill for skill in job_skills
        if skill not in resume_skills
    ]

    return missing_skills


# --------------------------------------------------
# RESUME IMPROVEMENT SCORE
# --------------------------------------------------

def calculate_resume_improvement_score(
    found_sections,
    missing_sections,
    weak_phrases,
    content_suggestions
):

    total_sections = len(SECTION_KEYWORDS)

    section_score = (
        len(found_sections) / total_sections
    ) * 60 if total_sections else 0

    weak_penalty = min(
        len(weak_phrases) * 4,
        20
    )

    # Do not penalize the generic fallback suggestion
    content_penalty = min(
        max(len(content_suggestions) - 1, 0) * 5,
        20
    )

    score = (
        section_score
        + (20 - weak_penalty)
        + (20 - content_penalty)
    )

    return max(0, min(100, round(score)))

# --------------------------------------------------
# PRIORITY-BASED CAREER ACTION PLAN
# --------------------------------------------------

def generate_priority_action_plan(missing_skills, selected_role):

    role_skills = JOB_ROLES.get(selected_role, [])

    action_plan = []

    for skill in missing_skills:

        if skill in role_skills:

            position = role_skills.index(skill)

            if position < 3:
                priority = "High"

            elif position < 5:
                priority = "Medium"

            else:
                priority = "Low"

        else:
            priority = "Medium"

        details = LEARNING_ROADMAP.get(
            skill,
            {
                "topics": f"Learn the fundamentals and practical applications of {skill}",
                "project": f"Build a beginner-level project using {skill}",
                "resource": f"https://www.google.com/search?q=learn+{skill}"
            }
        )

        action_plan.append({
            "Skill": skill,
            "Priority": priority,
            "Topics": details["topics"],
            "Project": details["project"],
            "Resource": details["resource"]
        })

    priority_order = {
        "High": 1,
        "Medium": 2,
        "Low": 3
    }

    action_plan.sort(
        key=lambda item: priority_order[item["Priority"]]
    )

    return action_plan


def generate_weekly_learning_plan(action_plan):

    weekly_plan = {
        "Week 1": [],
        "Week 2": [],
        "Week 3": [],
        "Week 4": []
    }

    if not action_plan:
        return weekly_plan

    total_skills = len(action_plan)

    skills_per_week = max(
        1,
        (total_skills + 3) // 4
    )

    for index, item in enumerate(action_plan):

        week_number = min(
            4,
            (index // skills_per_week) + 1
        )

        week_name = f"Week {week_number}"

        weekly_plan[week_name].append({
            "Skill": item["Skill"],
            "Priority": item["Priority"],
            "Learning Task": (
                f"Study and practise: {item['Topics']}"
            ),
            "Project Task": item["Project"],
            "Resource": item["Resource"]
        })

    return weekly_plan
# --------------------------------------------------
# END OF PART 1
# --------------------------------------------------
# --------------------------------------------------
# STREAMLIT APPLICATION INTERFACE
# --------------------------------------------------

st.title("🎯 CareerAI")
st.subheader(
    "AI-Powered Career Intelligence and Job Readiness Assessment System"
)

st.write(
    "Analyze your resume, identify skill gaps, discover suitable "
    "career opportunities and receive personalized improvement suggestions."
)

st.divider()


# --------------------------------------------------
# RESUME UPLOAD
# --------------------------------------------------

st.header("📄 Upload Your Resume")

uploaded_file = st.file_uploader(
    "Upload your resume in PDF format",
    type=["pdf"]
)

# --------------------------------------------------
# JOB DESCRIPTION
# --------------------------------------------------

st.header("💼 Job Description")

job_description = st.text_area(
    "Paste the job description here",
    height=200,
    placeholder="Paste the job requirements and responsibilities here..."
)


# --------------------------------------------------
# ANALYZE BUTTON
# --------------------------------------------------

if st.button("🚀 Analyze My Career Readiness", type="primary"):

    st.session_state["analysis_submitted"] = True


if st.session_state.get("analysis_submitted", False):

    if uploaded_file is None:

        st.error("Please upload your resume first.")

    elif not job_description.strip():

        st.error("Please enter a job description.")

    else:

        try:

            with st.spinner("Analyzing your resume..."):

                # Resume extraction
                resume_text = extract_resume_text(uploaded_file)

                if not resume_text.strip():

                    st.error(
                        "No readable text was found in this PDF. "
                        "Please upload a text-based PDF resume."
                    )

                    st.stop()

                # Skill extraction
                resume_skills = extract_skills(resume_text)
                job_skills = extract_skills(job_description)

                matched_skills = [
                    skill for skill in job_skills
                    if skill in resume_skills
                ]

                missing_skills = [
                    skill for skill in job_skills
                    if skill not in resume_skills
                ]

                # Skill match score
                if job_skills:

                    skill_match_score = round(
                        len(matched_skills) / len(job_skills) * 100,
                        2
                    )

                else:

                    skill_match_score = 0

                # NLP similarity
                similarity_score = calculate_similarity(
                    resume_text,
                    job_description
                )

                # Role recommendations
                role_recommendations = recommend_job_roles(
                resume_skills,
                resume_text
                )
                
                # Learning roadmap
                roadmap = generate_learning_roadmap(
                    missing_skills
                )

                # Resume improvement analysis
                found_sections, missing_sections = (
                    detect_resume_sections(resume_text)
                )

                weak_phrases = detect_weak_phrases(
                    resume_text
                )

                content_suggestions = generate_content_suggestions(
                    resume_text
                )

                missing_keywords = find_missing_keywords(
                    resume_text,
                    job_description
                )

                resume_improvement_score = (
                    calculate_resume_improvement_score(
                        found_sections,
                        missing_sections,
                        weak_phrases,
                        content_suggestions
                    )
                )

            st.markdown(
    """
    <div style="
        background-color: #EDE5F6;
        color: #403451;
        border: 1px solid #CBB9DF;
        border-left: 5px solid #79619C;
        border-radius: 10px;
        padding: 14px 18px;
        font-weight: 600;
        margin: 10px 0;
    ">
        ✓ Resume analysis completed successfully!
    </div>
    """,
    unsafe_allow_html=True
)

            st.divider()

            # --------------------------------------------------
           # EXTRACTED RESUME
            # --------------------------------------------------

            st.markdown(
                """
                <h2 style="
                    color: #70449A;
                    font-weight: 700;
                ">
                    📃 Extracted Resume Text
                </h2>
                """,
                unsafe_allow_html=True
            )

            with st.expander("View extracted resume text"):

                st.markdown(
                    f"""
                    <div style="
                        background-color: #EDE5F6;
                        color: #403451;
                        border: 1px solid #CBB9DF;
                        border-radius: 12px;
                        padding: 18px;
                        line-height: 1.7;
                        white-space: pre-wrap;
                        overflow-wrap: anywhere;
                        font-size: 14px;
                    ">{resume_text}</div>
                    """,
                    unsafe_allow_html=True
                )
            # --------------------------------------------------
            # IDENTIFIED SKILLS
            # --------------------------------------------------

            st.header("🧠 Identified Resume Skills")

            if resume_skills:

                st.write(", ".join(resume_skills))

            else:

                st.warning("No known skills were detected.")

            st.divider()

            # --------------------------------------------------
            # CAREER DASHBOARD
            # --------------------------------------------------

            st.header("📊 Career Intelligence Dashboard")

            col1, col2, col3, col4 = st.columns(4)

            col1.metric(
                "Skill Match Score",
                f"{skill_match_score}%"
            )

            col2.metric(
                "NLP Similarity",
                f"{similarity_score}%"
            )

            col3.metric(
                "Matched Skills",
                len(matched_skills)
            )

            col4.metric(
                "Missing Skills",
                len(missing_skills)
            )

            st.subheader("Skill Match Progress")

            st.progress(
                skill_match_score / 100
            )

          # --------------------------------------------------
            # MATCHED AND MISSING SKILLS
            # --------------------------------------------------

            # Matching Skills
            st.subheader("✅ Matching Skills")

            if matched_skills:

                st.markdown(
                    f"""
                    <div style="
                        background: #EDE5F6;
                        color: #403451;
                        border: 1px solid #CBB9DF;
                        border-radius: 12px;
                        padding: 18px;
                        margin: 8px 0 18px 0;
                        font-size: 15px;
                        line-height: 1.8;
                        width: 100%;
                        box-sizing: border-box;
                    ">
                        <div style="
                            color: #60358A;
                            font-size: 16px;
                            font-weight: 700;
                            margin-bottom: 8px;
                        ">
                            Successfully Matched Skills
                        </div>
                        <div style="color: #403451;">
                            {escape(", ".join(matched_skills))}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

            else:

                st.markdown(
                    """
                    <div style="
                        background: #EDE5F6;
                        color: #403451;
                        border: 1px solid #CBB9DF;
                        border-radius: 12px;
                        padding: 18px;
                        margin: 8px 0 18px 0;
                        width: 100%;
                        box-sizing: border-box;
                    ">
                        No matching skills detected.
                    </div>
                    """,
                    unsafe_allow_html=True
                )

            # Missing Skills
            st.subheader("⚠️ Missing Skills")

            if missing_skills:

                st.markdown(
                    f"""
                    <div style="
                        background: #EDE5F6;
                        color: #403451;
                        border: 1px solid #CBB9DF;
                        border-radius: 12px;
                        padding: 18px;
                        margin: 8px 0 18px 0;
                        font-size: 15px;
                        line-height: 1.8;
                        width: 100%;
                        box-sizing: border-box;
                    ">
                        <div style="
                            color: #60358A;
                            font-size: 16px;
                            font-weight: 700;
                            margin-bottom: 8px;
                        ">
                            Skills Recommended for Improvement
                        </div>
                        <div style="color: #403451;">
                            {escape(", ".join(missing_skills))}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

            else:

                st.markdown(
                    """
                    <div style="
                        background: #EDE5F6;
                        color: #403451;
                        border: 1px solid #CBB9DF;
                        border-radius: 12px;
                        padding: 18px;
                        margin: 8px 0 18px 0;
                        width: 100%;
                        box-sizing: border-box;
                    ">
                        No missing skills detected.
                    </div>
                    """,
                    unsafe_allow_html=True
                )
                       # --------------------------------------------------
            # SKILL DISTRIBUTION CHART
            # --------------------------------------------------

            st.subheader("Skill Distribution")

            if job_skills:

                skill_chart_data = pd.DataFrame({
                    "Category": [
                        "Matched Skills",
                        "Missing Skills"
                    ],
                    "Count": [
                        len(matched_skills),
                        len(missing_skills)
                    ]
                })

                if skill_chart_data["Count"].sum() > 0:

                    fig = px.pie(
                        skill_chart_data,
                        names="Category",
                        values="Count",
                        hole=0.45,
                        title="Matched vs Missing Skills",
                        color="Category",
                        color_discrete_map={
                            "Matched Skills": "#8056A6",
                            "Missing Skills": "#D8C7EA"
                        }
                    )

                    fig.update_traces(
                        textinfo="percent+label",
                        textposition="inside",
                        marker=dict(
                            line=dict(
                                color="#FFFFFF",
                                width=2
                            )
                        )
                    )

                    fig.update_layout(
                        font=dict(color="#403451"),
                        title_font=dict(
                            color="#60358A",
                            size=18
                        ),
                        legend=dict(
                            font=dict(color="#403451")
                        ),
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(0,0,0,0)"
                    )

                    st.plotly_chart(
                        fig,
                        use_container_width=True
                    )
           # --------------------------------------------------
            # JOB ROLE RECOMMENDATIONS
            # --------------------------------------------------

            st.divider()

            st.markdown(
                """
                <h2 style="color: #70449A; font-weight: 700;">
                    🎯 Recommended Job Roles
                </h2>
                """,
                unsafe_allow_html=True
            )

            if role_recommendations:

                role_df = pd.DataFrame(
                    role_recommendations
                )

                fig_roles = px.bar(
                    role_df,
                    x="Compatibility",
                    y="Role",
                    orientation="h",
                    title="Job Role Compatibility",
                    text="Compatibility",
                    labels={
                        "Compatibility": "Compatibility (%)",
                        "Role": "Job Role"
                    },
                    color_discrete_sequence=["#B99AD8"]
                )

                fig_roles.update_traces(
                    texttemplate="%{text:.1f}%",
                    textposition="outside",
                    textfont=dict(
                        color="#403451",
                        size=12
                    ),
                    marker_line_color="#8965AD",
                    marker_line_width=1
                )

                fig_roles.update_layout(
                    title=dict(
                        font=dict(
                            color="#60358A",
                            size=20
                        )
                    ),
                    font=dict(
                        color="#403451",
                        size=13
                    ),
                    xaxis=dict(
                        title_font=dict(color="#60358A"),
                        tickfont=dict(color="#403451"),
                        gridcolor="#E3D8EF",
                        range=[0, 115]
                    ),
                    yaxis=dict(
                        title_font=dict(color="#60358A"),
                        tickfont=dict(
                            color="#403451",
                            size=12
                        ),
                        autorange="reversed"
                    ),
                    paper_bgcolor="#F7F6FA",
                    plot_bgcolor="#F7F6FA",
                    margin=dict(l=150, r=50, t=65, b=55),
                    height=max(400, len(role_df) * 48)
                )

                st.plotly_chart(
                    fig_roles,
                    use_container_width=True
                )

                for role in role_recommendations:

                    with st.expander(
                        f"{role['Role']} – {role['Compatibility']}%"
                    ):

                        st.markdown(
                            "<p style='color:#70449A; font-weight:700;'>Matched Skills:</p>",
                            unsafe_allow_html=True
                        )

                        if role["Matched Skills"]:

                            st.markdown(
                                f"<p style='color:#403451;'>{', '.join(role['Matched Skills'])}</p>",
                                unsafe_allow_html=True
                            )

                        else:

                            st.markdown(
                                "<p style='color:#403451;'>No matching skills.</p>",
                                unsafe_allow_html=True
                            )

                        st.markdown(
                            "<p style='color:#70449A; font-weight:700;'>Skills to Learn:</p>",
                            unsafe_allow_html=True
                        )

                        if role["Missing Skills"]:

                            st.markdown(
                                f"<p style='color:#403451;'>{', '.join(role['Missing Skills'])}</p>",
                                unsafe_allow_html=True
                            )

                        else:

                            st.markdown(
                                """
                                <div style="
                                    background-color: #EDE5F6;
                                    color: #403451;
                                    border: 1px solid #CBB9DF;
                                    border-radius: 9px;
                                    padding: 10px 14px;
                                    font-weight: 600;
                                ">
                                    ✓ All listed role skills were detected.
                                </div>
                                """,
                                unsafe_allow_html=True
                            )

            else:
                st.info("No suitable job role recommendations found.")

            # --------------------------------------------------
            # --------------------------------------------------
            # SKILL GAP ANALYSIS
            # --------------------------------------------------

            st.divider()

            st.header("📉 Skill Gap Analysis")

            if missing_skills:

                gap_df = pd.DataFrame({
                    "Missing Skill": missing_skills,
                    "Gap": [1] * len(missing_skills)
                })

                fig_gap = px.bar(
                    gap_df,
                    x="Missing Skill",
                    y="Gap",
                    title="Skills You Need to Develop",
                    color_discrete_sequence=["#8965AD"]
                )

                fig_gap.update_layout(
                    template="plotly_white",
                    paper_bgcolor="#EDE5F6",
                    plot_bgcolor="#EDE5F6",
                    font=dict(
                        color="#403451",
                        family="Arial",
                        size=13
                    ),
                    title_font=dict(
                        color="#60358A",
                        size=20
                    ),
                    xaxis=dict(
                        title_font=dict(color="#60358A"),
                        tickfont=dict(color="#403451"),
                        showgrid=False
                    ),
                    yaxis=dict(
                        title_font=dict(color="#60358A"),
                        tickfont=dict(color="#403451"),
                        showgrid=True,
                        gridcolor="#D8CBE8"
                    ),
                    margin=dict(l=30, r=30, t=65, b=50)
                )

                fig_gap.update_traces(
                    marker_line_color="#70449A",
                    marker_line_width=1.2
                )

                st.plotly_chart(
                    fig_gap,
                    use_container_width=True
                )

            else:

                st.markdown(
                    """
                    <div style="
                        background-color: #EDE5F6;
                        color: #403451;
                        border: 1px solid #CBB9DF;
                        border-radius: 12px;
                        padding: 18px;
                        margin: 10px 0;
                    ">
                        <strong style="color: #60358A;">
                            No Skill Gaps Detected
                        </strong>
                        <br>
                        Your existing skills match the recognized
                        requirements of this job description.
                    </div>
                    """,
                    unsafe_allow_html=True
                )

            # --------------------------------------------------
            # PERSONALIZED LEARNING ROADMAP
            # --------------------------------------------------

            st.divider()

            st.header("🗺️ Personalized Learning Roadmap")

            if roadmap:

                st.write(
                    "Follow this roadmap to develop the skills "
                    "required by your job description."
                )

                for index, item in enumerate(roadmap, start=1):

                    with st.container(border=True):

                        st.markdown(
                            f"### 📚 Step {index}: Learn {escape(str(item['Skill']))}"
                        )

                        st.markdown("**Topics to Learn:**")
                        st.write(item["Topics"])

                        st.markdown("**Suggested Project:**")
                        st.write(item["Project"])

                        st.markdown("**Learning Resource:**")

                        st.link_button(
                            "Open Learning Resource ↗",
                            item["Resource"]
                        )

            else:

                with st.container(border=True):

                    st.subheader("✓ Great! No Missing Skills Detected")

                    st.write(
                        "Keep strengthening your existing skills "
                        "and continue learning."
                    )
            # --------------------------------------------------
          # --------------------------------------------------
            # PRIORITY-BASED CAREER ACTION PLAN
            # --------------------------------------------------

            st.divider()

            st.header("🎯 Priority-Based Career Action Plan")

            st.markdown(
                """
                <p style="color: #403451;">
                    Get a personalized action plan that helps you
                    prioritize missing skills, follow a learning
                    sequence and complete practical projects.
                </p>
                """,
                unsafe_allow_html=True
            )

            # Automatically identify the most relevant recommended role
            recommended_roles = [
                item["Role"]
                for item in role_recommendations
                if item["Role"] in JOB_ROLES
            ]

            recommended_roles = list(dict.fromkeys(recommended_roles))

            # Use the job-description-based recommendation.
            selected_role = (
                recommended_roles[0]
                if recommended_roles
                else None
            )

            # Calculate missing skills for the identified career role
            if selected_role:

                role_required_skills = JOB_ROLES.get(
                    selected_role, []
                )

                role_missing_skills = [
                    skill for skill in role_required_skills
                    if skill not in resume_skills
                ]

                action_plan = generate_priority_action_plan(
                    role_missing_skills,
                    selected_role
                )

            else:

                action_plan = []

            weekly_plan = generate_weekly_learning_plan(
                action_plan
            )

            # --------------------------------------------------
            # SKILL PRIORITY ANALYSIS
            # --------------------------------------------------

            st.subheader("📌 Skill Priority Analysis")

            st.markdown(
                """
                <p style="color: #403451;">
                    Priority is estimated using the position of
                    each skill in the predefined requirements
                    for the identified career role.
                </p>
                """,
                unsafe_allow_html=True
            )

            if action_plan:

                st.markdown(
                    f"""
                    <div style="
                        background-color: #EDE5F6;
                        border: 1px solid #CBB9DF;
                        border-radius: 12px;
                        padding: 14px;
                        margin-bottom: 15px;
                    ">
                        <strong style="color: #60358A;">
                            Recommended Career Role
                        </strong>
                        <div style="
                            color: #403451;
                            margin-top: 6px;
                            font-size: 16px;
                        ">
                            {escape(str(selected_role))}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

                priority_col1, priority_col2, priority_col3 = st.columns(3)

                high_count = sum(
                    1 for item in action_plan
                    if item["Priority"] == "High"
                )

                medium_count = sum(
                    1 for item in action_plan
                    if item["Priority"] == "Medium"
                )

                low_count = sum(
                    1 for item in action_plan
                    if item["Priority"] == "Low"
                )

                priority_col1.metric(
                    "High Priority", high_count
                )

                priority_col2.metric(
                    "Medium Priority", medium_count
                )

                priority_col3.metric(
                    "Low Priority", low_count
                )

                for item in action_plan:

                    with st.expander(
                        f"📚 {item['Skill']} — {item['Priority']} Priority"
                    ):

                        if item["Priority"] == "High":

                            st.markdown(
                                """
                                <div style="
                                    background-color: #EDE5F6;
                                    color: #403451;
                                    border: 1px solid #CBB9DF;
                                    border-radius: 10px;
                                    padding: 12px;
                                ">
                                    <strong style="color: #60358A;">
                                        Learn this skill first.
                                    </strong>
                                </div>
                                """,
                                unsafe_allow_html=True
                            )

                        elif item["Priority"] == "Medium":

                            st.markdown(
                                """
                                <div style="
                                    background-color: #EDE5F6;
                                    color: #403451;
                                    border: 1px solid #CBB9DF;
                                    border-radius: 10px;
                                    padding: 12px;
                                ">
                                    Learn this skill after the
                                    high-priority skills.
                                </div>
                                """,
                                unsafe_allow_html=True
                            )

                        else:

                            st.markdown(
                                """
                                <div style="
                                    background-color: #EDE5F6;
                                    color: #403451;
                                    border: 1px solid #CBB9DF;
                                    border-radius: 10px;
                                    padding: 12px;
                                ">
                                    Learn this skill after the
                                    more important requirements.
                                </div>
                                """,
                                unsafe_allow_html=True
                            )

                        st.markdown(
                            "**Topics to Learn:**"
                        )
                        st.write(item["Topics"])

                        st.markdown(
                            "**Suggested Practical Project:**"
                        )
                        st.write(item["Project"])

                        st.markdown(
                            f"[Open Learning Resource ↗]({item['Resource']})"
                        )

            elif selected_role:

                st.markdown(
                    """
                    <div style="
                        background-color: #EDE5F6;
                        color: #403451;
                        border: 1px solid #CBB9DF;
                        border-radius: 12px;
                        padding: 18px;
                    ">
                        <strong style="color: #60358A;">
                            No Skill Gaps Detected
                        </strong>
                        <br>
                        You can focus on advanced learning
                        and practical projects.
                    </div>
                    """,
                    unsafe_allow_html=True
                )

            else:

                st.markdown(
                    """
                    <div style="
                        background-color: #EDE5F6;
                        color: #403451;
                        border: 1px solid #CBB9DF;
                        border-radius: 12px;
                        padding: 18px;
                    ">
                        <strong style="color: #60358A;">
                            Career Role Not Identified
                        </strong>
                        <br>
                        Please provide a clearer job description
                        so CareerAI can identify a relevant role
                        and generate a career action plan.
                    </div>
                    """,
                    unsafe_allow_html=True
                ) 
                   # --------------------------------------------------
          # WEEKLY LEARNING PLAN
            # --------------------------------------------------

            # Custom styling for learning plan
            st.markdown(
                """
                <style>

                /* Learning Plan Heading */
                div[data-testid="stMarkdownContainer"] h3 {
                    color: #70449A !important;
                }

                /* Week Expander Headings */
                div[data-testid="stExpander"] summary,
                div[data-testid="stExpander"] summary p,
                div[data-testid="stExpander"] summary span {
                    color: #60358A !important;
                    -webkit-text-fill-color: #60358A !important;
                    font-weight: 700 !important;
                }

                div[data-testid="stExpander"] summary:hover,
                div[data-testid="stExpander"] summary:hover p,
                div[data-testid="stExpander"] summary:hover span {
                    color: #60358A !important;
                    -webkit-text-fill-color: #60358A !important;
                }

                /* Checkbox Text */
                div[data-testid="stCheckbox"] label,
                div[data-testid="stCheckbox"] label p {
                    color: #403451 !important;
                    -webkit-text-fill-color: #403451 !important;
                }

                /* Checkbox Accent */
                div[data-testid="stCheckbox"] input {
                    accent-color: #8965AD !important;
                }

                div[data-testid="stCheckbox"] [role="checkbox"] {
                    accent-color: #8965AD !important;
                    border-color: #8965AD !important;
                }

                div[data-testid="stCheckbox"] [role="checkbox"][aria-checked="true"] {
                    background-color: #8965AD !important;
                    border-color: #8965AD !important;
                }

                /* Learning Progress Text */
                div[data-testid="stProgress"] {
                    background-color: #EDE5F6 !important;
                }

                div[data-testid="stProgress"] > div > div {
                    background-color: #8965AD !important;
                }
                
                /* Personalized Learning Roadmap Resource Buttons */
                div[data-testid="stLinkButton"] a {
                    background-color: #79619C !important;
                    color: #FFFFFF !important;
                    border: 1px solid #79619C !important;
                    border-radius: 9px !important;
                    font-weight: 600 !important;
                    text-decoration: none !important;
                }

                div[data-testid="stLinkButton"] a:hover {
                    background-color: #60358A !important;
                    color: #FFFFFF !important;
                    border-color: #60358A !important;
                }

                            /* Uploaded Resume - Filename and Container */
                [data-testid="stFileUploader"] section {
                    background-color: #F0EAF7 !important;
                    border: 1px solid #CBB9DF !important;
                    border-radius: 10px !important;
                }

                [data-testid="stFileUploader"] [data-testid="stFileUploaderFile"] {
                    background-color: #EDE5F6 !important;
                    border: 1px solid #CBB9DF !important;
                    border-radius: 8px !important;
                }

                [data-testid="stFileUploader"] [data-testid="stFileUploaderFile"] * {
                    color: #403451 !important;
                    -webkit-text-fill-color: #403451 !important;
                }

                /* Analyze Button */
                .stButton button,
                .stFormSubmitButton button,
                [data-testid="stButton"] button,
                [data-testid="stFormSubmitButton"] button {
                    background-color: #79619C !important;
                    color: #FFFFFF !important;
                    -webkit-text-fill-color: #FFFFFF !important;
                    border: 1px solid #79619C !important;
                    border-radius: 10px !important;
                    font-weight: 700 !important;
                    opacity: 1 !important;
                }

                .stButton button p,
                .stFormSubmitButton button p,
                [data-testid="stButton"] button p,
                [data-testid="stFormSubmitButton"] button p {
                    color: #FFFFFF !important;
                    -webkit-text-fill-color: #FFFFFF !important;
                }

                .stButton button:hover,
                .stFormSubmitButton button:hover {
                    background-color: #60358A !important;
                    border-color: #60358A !important;
                }

                [data-testid="stFileUploaderFile"] * {
                    color: #403451 !important;
                }

                [data-testid="stFileUploaderFileName"] {
                    color: #403451 !important;
                    font-weight: 600 !important;
                }

                            /* Uploaded Resume - Filename and Container */
                [data-testid="stFileUploader"] section {
                    background-color: #F0EAF7 !important;
                    border: 1px solid #CBB9DF !important;
                    border-radius: 10px !important;
                }

                [data-testid="stFileUploader"] [data-testid="stFileUploaderFile"] {
                    background-color: #EDE5F6 !important;
                    border: 1px solid #CBB9DF !important;
                    border-radius: 8px !important;
                }

                [data-testid="stFileUploader"] [data-testid="stFileUploaderFile"] * {
                    color: #403451 !important;
                    -webkit-text-fill-color: #403451 !important;
                }

                /* Analyze Button */
                .stButton button,
                .stFormSubmitButton button,
                [data-testid="stButton"] button,
                [data-testid="stFormSubmitButton"] button {
                    background-color: #79619C !important;
                    color: #FFFFFF !important;
                    -webkit-text-fill-color: #FFFFFF !important;
                    border: 1px solid #79619C !important;
                    border-radius: 10px !important;
                    font-weight: 700 !important;
                    opacity: 1 !important;
                }

                .stButton button p,
                .stFormSubmitButton button p,
                [data-testid="stButton"] button p,
                [data-testid="stFormSubmitButton"] button p {
                    color: #FFFFFF !important;
                    -webkit-text-fill-color: #FFFFFF !important;
                }

                .stButton button:hover,
                .stFormSubmitButton button:hover {
                    background-color: #60358A !important;
                    border-color: #60358A !important;
                }

                div[data-testid="stButton"] > button p,
                div[data-testid="stButton"] > button span {
                    color: #FFFFFF !important;
                }

                div[data-testid="stButton"] > button:hover {
                    background-color: #60358A !important;
                    color: #FFFFFF !important;
                    border-color: #60358A !important;
                                }
                /* Professional uploaded PDF display */

                [data-testid="stFileUploaderFile"] {
                    background-color: #EDE5F6 !important;
                    border: 1px solid #79619C !important;
                    border-radius: 10px !important;
                    padding: 10px !important;
                }

                [data-testid="stFileUploaderFile"] * {
                    color: #403451 !important;
                    opacity: 1 !important;
                }
                                /* =====================================
                CAREERAI - READABLE RESULT HEADINGS
                ===================================== */

                /* Extracted Resume Text and Recommended Job Roles */
                div[data-testid="stMarkdownContainer"] h1,
                div[data-testid="stMarkdownContainer"] h2,
                div[data-testid="stMarkdownContainer"] h3,
                div[data-testid="stMarkdownContainer"] h4 {
                    color: #60358A !important;
                    -webkit-text-fill-color: #60358A !important;
                    opacity: 1 !important;
                }

                /* Four-Week Learning Plan - Week headings */
                div[data-testid="stExpander"] summary,
                div[data-testid="stExpander"] summary *,
                div[data-testid="stExpander"] summary p {
                    color: #60358A !important;
                    -webkit-text-fill-color: #60358A !important;
                    opacity: 1 !important;
                    font-weight: 700 !important;
                                }
                            /* =================================
                LEARNING PROGRESS TRACKER
                ================================= */

                /* Completed Tasks and Overall Progress cards */
                div[data-testid="stMetric"] {
                    background-color: #F0EAF7 !important;
                    border: 1px solid #CBB9DF !important;
                    border-radius: 12px !important;
                    padding: 16px !important;
                }

                /* Metric labels and values */
                div[data-testid="stMetric"] label,
                div[data-testid="stMetric"] label *,
                div[data-testid="stMetricValue"],
                div[data-testid="stMetricValue"] *,
                div[data-testid="stMetricDelta"] {
                    color: #403451 !important;
                    -webkit-text-fill-color: #403451 !important;
                }

                /* Progress bar track */
                div[data-testid="stProgress"] > div {
                    background-color: #E5D9F1 !important;
                    border-radius: 20px !important;
                }

                /* Progress bar fill */
                div[data-testid="stProgress"] [role="progressbar"] > div {
                    background-color: #8056A6 !important;
                }

                /* Success and information messages */
                div[data-testid="stAlert"] {
                    background-color: #F0EAF7 !important;
                    border: 1px solid #CBB9DF !important;
                    border-radius: 10px !important;
                }

                div[data-testid="stAlert"] * {
                    color: #403451 !important;
                    -webkit-text-fill-color: #403451 !important;
                }

                /* Session information caption */
                div[data-testid="stCaptionContainer"] p {
                    color: #554767 !important;
                    -webkit-text-fill-color: #554767 !important;
                }
                                /* =================================
                CAREERAI - PROFESSIONAL RESUME UPLOAD
                ================================= */

                /* Upload section heading */
                div[data-testid="stHeading"] h2 {
                    color: #60358A !important;
                    -webkit-text-fill-color: #60358A !important;
                    font-weight: 700 !important;
                }

                /* Upload instruction */
                [data-testid="stFileUploader"] label,
                [data-testid="stFileUploader"] label p {
                    color: #403451 !important;
                    -webkit-text-fill-color: #403451 !important;
                    font-size: 15px !important;
                    font-weight: 600 !important;
                }

                /* Main upload area */
                [data-testid="stFileUploaderDropzone"] {
                    background-color: #F7F4FB !important;
                    border: 2px dashed #A58AC3 !important;
                    border-radius: 12px !important;
                    padding: 20px !important;
                }

                /* Upload area text */
                [data-testid="stFileUploaderDropzone"] * {
                    color: #403451 !important;
                    -webkit-text-fill-color: #403451 !important;
                }

                /* Browse files button */
                [data-testid="stFileUploaderDropzone"] button {
                    background-color: #79619C !important;
                    color: #FFFFFF !important;
                    border: 1px solid #79619C !important;
                    border-radius: 8px !important;
                    font-weight: 600 !important;
                }

                [data-testid="stFileUploaderDropzone"] button * {
                    color: #FFFFFF !important;
                    -webkit-text-fill-color: #FFFFFF !important;
                }

                /* Analyze button */
                div[data-testid="stButton"] > button {
                    background-color: #79619C !important;
                    color: #FFFFFF !important;
                    border: 1px solid #79619C !important;
                    border-radius: 10px !important;
                    font-weight: 700 !important;
                }

                div[data-testid="stButton"] > button:hover {
                    background-color: #60358A !important;
                    border-color: #60358A !important;
                }
                                /* FIX: Learning Progress Success Message */

                div[data-testid="stAlert"],
                div[data-testid="stAlert"] > div,
                div[data-testid="stAlert"] [role="alert"] {
                    background-color: #F0EAF7 !important;
                    background: #F0EAF7 !important;
                    border: 2px solid #CBB9DF !important;
                    border-radius: 12px !important;
                }

                /* Make success message text clearly visible */
                div[data-testid="stAlert"] *,
                div[data-testid="stAlert"] p,
                div[data-testid="stAlert"] span {
                    color: #403451 !important;
                    -webkit-text-fill-color: #403451 !important;
                    opacity: 1 !important;
                }

                /* Success message emphasis */
                div[data-testid="stAlert"] p {
                    font-weight: 600 !important;
                }
                </style>
                """,
                unsafe_allow_html=True
            )

            st.markdown(
                """
                <h3 style="color:#70449A;">
                    📅 Your 4-Week Learning Plan
                </h3>
                """,
                unsafe_allow_html=True
            )

            if action_plan:

                st.markdown(
                    """
                    <p style="
                        color:#403451;
                        font-size:15px;
                    ">
                        Follow these suggested weekly activities to work
                        towards improving your job readiness.
                    </p>
                    """,
                    unsafe_allow_html=True
                )

                    # Keep completed tasks during the current app session

            if "career_completed_tasks" not in st.session_state:
                st.session_state.career_completed_tasks = {}

            total_tasks = 0
            completed_tasks = 0

            for week, tasks in weekly_plan.items():

                with st.expander(
                    week,
                    expanded=(week == "Week 1")
                ):

                    if tasks:

                        for task in tasks:

                            st.markdown(
                                f"""
                                <div style="
                                    background-color:#EDE5F6;
                                    border:1px solid #CBB9DF;
                                    border-radius:10px;
                                    padding:12px;
                                    margin-bottom:10px;
                                ">
                                    <h4 style="color:#60358A !important; margin:0;">
                                        {task['Skill']}
                                    </h4>
                                    <p style="color:#70449A !important; margin:5px 0 0 0; font-weight:bold;">
                                        {task['Priority']} Priority
                                    </p>
                                </div>
                                """,
                                unsafe_allow_html=True
                            )

                            learning_key = (
                                f"{week}_{task['Skill']}_learning"
                            )

                            project_key = (
                                f"{week}_{task['Skill']}_project"
                            )

                            learning_done = st.checkbox(
                                task["Learning Task"],
                                key=learning_key
                            )

                            project_done = st.checkbox(
                                f"Practical project: {task['Project Task']}",
                                key=project_key
                            )

                            total_tasks += 2

                            if learning_done:
                                completed_tasks += 1

                            if project_done:
                                completed_tasks += 1

                            st.markdown(
                                f"""
                                <div style="
                                    background-color:#F7F2FC;
                                    border-left:4px solid #8965AD;
                                    border-radius:8px;
                                    padding:10px;
                                    margin:8px 0 15px 0;
                                ">
                                    <a href="{task['Resource']}"
                                       target="_blank"
                                       style="color:#60358A !important; font-weight:bold; text-decoration:none;">
                                       📚 Open Learning Resource
                                    </a>
                                </div>
                                """,
                                unsafe_allow_html=True
                            )

                            st.divider()

                    else:

                        st.markdown(
                            """
                            <div style="
                                background-color:#EDE5F6;
                                border:1px solid #CBB9DF;
                                border-radius:10px;
                                padding:14px;
                                color:#403451 !important;
                            ">
                                Use this week for revision, practice,
                                portfolio improvement and interview
                                preparation.
                            </div>
                            """,
                            unsafe_allow_html=True
                        )
            if total_tasks > 0:

                progress = completed_tasks / total_tasks

                st.markdown(
                    """
                    <h4 style="
                        color:#60358A !important;
                        margin-bottom:10px;
                    ">
                        📊 Learning Progress Tracker
                    </h4>

                    <div style="
                        background-color:#EDE5F6;
                        border:1px solid #CBB9DF;
                        border-radius:10px;
                        padding:14px 16px;
                        margin-bottom:12px;
                    ">
                        <p style="
                            color:#403451 !important;
                            font-size:15px;
                            font-weight:600;
                            margin:0;
                            line-height:1.6;
                        ">
                            Start with Week 1 and track your learning
                            progress by completing each activity.
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

                st.progress(progress)

                st.markdown(
                    f"""
                    <p style="
                        color:#60358A !important;
                        font-weight:bold;
                        font-size:15px;
                    ">
                        {completed_tasks} of {total_tasks} tasks completed
                    </p>
                    """,
                    unsafe_allow_html=True
                )
                     # Progress summary

                st.subheader("📈 Learning Progress Tracker")

                if total_tasks > 0:

                    progress_percentage = round(
                        completed_tasks / total_tasks * 100
                    )

                    progress_col1, progress_col2 = st.columns(2)

                    progress_col1.metric(
                        "Completed Tasks",
                        f"{completed_tasks}/{total_tasks}"
                    )

                    progress_col2.metric(
                        "Overall Progress",
                        f"{progress_percentage}%"
                    )

                    st.progress(
                        progress_percentage / 100
                    )

                    if progress_percentage == 100:

                        st.success(
                            "Congratulations! You have completed all "
                            "the activities in this learning plan."
                        )

                    elif progress_percentage > 0:

                        st.info(
                            "Good progress! Keep completing your weekly activities."
                        )

                    else:

                        st.info(
                            "Start with Week 1 and track your learning progress here."
                        )

                st.caption(
                    "Progress is maintained during the current Streamlit session. "
                    "It is not permanently saved after the session is reset."
                )

            else:

                st.info(
                    "Since no missing skills were detected, use the four weeks "
                    "for advanced projects, skill revision, portfolio development "
                    "and interview preparation."
                )
                        # --------------------------------------------------
                        # AI-BASED RESUME IMPROVEMENT SUGGESTIONS
                        # --------------------------------------------------

            st.divider()

            st.header("✨ AI-Based Resume Improvement Suggestions")

            st.write(
                "Review your resume's structure, wording, "
                "content and alignment with the selected job."
            )

            # Resume improvement score

            st.subheader("📈 Resume Improvement Score")

            score_col1, score_col2 = st.columns(2)

            score_col1.metric(
                "Improvement Score",
                f"{resume_improvement_score}/100"
            )

            score_col2.metric(
                "Detected Resume Sections",
                f"{len(found_sections)}/{len(SECTION_KEYWORDS)}"
            )

            st.progress(
                resume_improvement_score / 100
            )

            st.caption(
                "This is an indicative rule-based score, "
                "not an actual employer evaluation or hiring prediction."
            )
# RESUME SECTION ANALYSIS
            # --------------------------------------------------

            st.subheader("📑 Resume Section Analysis")

            section_col1, section_col2 = st.columns(2)

            with section_col1:

                st.markdown(
                    "<h4 style='color:#60358A;'>✓ Detected Sections</h4>",
                    unsafe_allow_html=True
                )

                if found_sections:

                    for section in found_sections:

                        st.markdown(
                            f"""
                            <div style="
                                background-color: #EDE5F6;
                                border: 1px solid #CBB9DF;
                                border-radius: 9px;
                                padding: 10px 14px;
                                margin-bottom: 8px;
                                color: #403451;
                            ">
                                ✓ {escape(str(section))}
                            </div>
                            """,
                            unsafe_allow_html=True
                        )

                else:

                    st.markdown(
                        """
                        <div style="
                            background-color: #EDE5F6;
                            border: 1px solid #CBB9DF;
                            border-radius: 9px;
                            padding: 12px;
                            color: #403451;
                        ">
                            No recognized sections detected.
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

            with section_col2:

                st.markdown(
                    "<h4 style='color:#60358A;'>＋ Sections to Consider Adding</h4>",
                    unsafe_allow_html=True
                )

                if missing_sections:

                    for section in missing_sections:

                        st.markdown(
                            f"""
                            <div style="
                                background-color: #F7F2FC;
                                border: 1px solid #CBB9DF;
                                border-radius: 9px;
                                padding: 10px 14px;
                                margin-bottom: 8px;
                                color: #403451;
                            ">
                                • {escape(str(section))}
                            </div>
                            """,
                            unsafe_allow_html=True
                        )

                else:

                    st.markdown(
                        """
                        <div style="
                            background-color: #EDE5F6;
                            border: 1px solid #CBB9DF;
                            border-radius: 9px;
                            padding: 12px;
                            color: #403451;
                        ">
                            ✓ All recognized resume sections were detected.
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

            st.caption(
                "Section detection is based on keywords. "
                "A section may be present even if its heading "
                "is not recognized by this analysis."
            )

            # WEAK ACTION WORD DETECTION
            # --------------------------------------------------

            st.subheader("✍️ Weak Action Word Detection")

            if weak_phrases:

                weak_df = pd.DataFrame(weak_phrases)

                styled_weak_df = (
                    weak_df.style
                    .set_properties(**{
                        "background-color": "#EDE5F6",
                        "color": "#403451",
                        "border-color": "#CBB9DF",
                        "padding": "10px"
                    })
                    .set_table_styles([
                        {
                            "selector": "th",
                            "props": [
                                ("background-color", "#DCCCEB"),
                                ("color", "#60358A"),
                                ("font-weight", "bold"),
                                ("padding", "10px")
                            ]
                        },
                        {
                            "selector": "td",
                            "props": [
                                ("border", "1px solid #CBB9DF")
                            ]
                        }
                    ])
                )

                st.dataframe(
                    styled_weak_df,
                    use_container_width=True,
                    hide_index=True
                )

                st.markdown(
                    """
                    <div style="
                        background-color: #F7F2FC;
                        border-left: 4px solid #8965AD;
                        border-radius: 8px;
                        padding: 12px;
                        color: #403451;
                        margin-top: 10px;
                    ">
                        💡 Use the suggested alternatives only when
                        they accurately describe your contribution.
                    </div>
                    """,
                    unsafe_allow_html=True
                )

            else:

                st.markdown(
                    """
                    <div style="
                        background-color: #EDE5F6;
                        border: 1px solid #CBB9DF;
                        border-radius: 9px;
                        padding: 12px;
                        color: #403451;
                    ">
                        ✓ No common weak phrases were detected.
                    </div>
                    """,
                    unsafe_allow_html=True
                )

            # RESUME CONTENT SUGGESTIONS
            # --------------------------------------------------

            st.subheader("💡 Resume Content Suggestions")

            if content_suggestions:

                for index, suggestion in enumerate(
                    content_suggestions,
                    start=1
                ):

                    st.markdown(
                        f"""
                        <div style="
                            background-color: #EDE5F6;
                            border: 1px solid #CBB9DF;
                            border-left: 5px solid #8965AD;
                            border-radius: 10px;
                            padding: 13px 15px;
                            margin-bottom: 10px;
                            color: #403451;
                        ">
                            <strong style="color:#60358A;">
                                Suggestion {index}
                            </strong>
                            <p style="
                                margin: 7px 0 0 0;
                                color: #403451;
                            ">
                                {escape(str(suggestion))}
                            </p>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

            else:

                st.markdown(
                    """
                    <div style="
                        background-color: #EDE5F6;
                        border: 1px solid #CBB9DF;
                        border-radius: 9px;
                        padding: 12px;
                        color: #403451;
                    ">
                        No additional content suggestions available.
                    </div>
                    """,
                    unsafe_allow_html=True
                )

           # JOB KEYWORD ALIGNMENT
            # --------------------------------------------------

            st.subheader("🎯 Job Description Keyword Alignment")

            if missing_keywords:

                st.markdown(
                    """
                    <div style="
                        background-color: #F7F2FC;
                        border: 1px solid #CBB9DF;
                        border-left: 5px solid #8965AD;
                        border-radius: 10px;
                        padding: 13px 15px;
                        margin-bottom: 12px;
                    ">
                        <strong style="color:#60358A;">
                            Skills to Consider Adding
                        </strong>
                        <p style="
                            color: #403451;
                            margin: 6px 0 0 0;
                        ">
                            These job-related skills were not detected
                            in your resume:
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

                for skill in missing_keywords:

                    st.markdown(
                        f"""
                        <div style="
                            background-color: #EDE5F6;
                            border: 1px solid #CBB9DF;
                            border-radius: 8px;
                            padding: 9px 13px;
                            margin-bottom: 7px;
                            color: #403451;
                        ">
                            • {escape(str(skill))}
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

                st.markdown(
                    """
                    <div style="
                        background-color: #F7F2FC;
                        border-left: 4px solid #8965AD;
                        border-radius: 8px;
                        padding: 12px;
                        margin-top: 12px;
                        color: #403451;
                    ">
                        💡 If you genuinely possess these skills,
                        consider mentioning them in the appropriate
                        resume section.
                    </div>
                    """,
                    unsafe_allow_html=True
                )

            else:

                st.markdown(
                    """
                    <div style="
                        background-color: #EDE5F6;
                        border: 1px solid #CBB9DF;
                        border-left: 5px solid #8965AD;
                        border-radius: 10px;
                        padding: 14px;
                        color: #403451;
                    ">
                        ✓ All recognized job-description skills
                        were detected in your resume.
                    </div>
                    """,
                    unsafe_allow_html=True
                )
       # Final recommendations

            st.subheader("🚀 Final Resume Improvement Recommendations")

            final_recommendations = []

            if missing_sections:

                final_recommendations.append(
                    "Review your resume structure and consider "
                    "adding relevant missing sections."
                )

            if weak_phrases:

                final_recommendations.append(
                    "Replace weak expressions with stronger "
                    "and more professional language."
                )

            if missing_keywords:

                final_recommendations.append(
                    "Improve job alignment by including relevant "
                    "skills you genuinely possess."
                )

            final_recommendations.append(
                "Highlight relevant academic projects, "
                "internships, research, practical assignments "
                "or professional experience."
            )

            final_recommendations.append(
                "Clearly explain your responsibilities, "
                "individual contributions and genuine achievements."
            )

            final_recommendations.append(
                "Proofread your resume for spelling, grammar "
                "and consistent formatting."
            )

            for recommendation in final_recommendations:

                st.write(f"• {recommendation}")

            st.divider()
# --------------------------------------------------
            # SMART RESUME REWRITING ASSISTANT
            # --------------------------------------------------

            st.divider()

            st.header("🤖 Smart Resume Rewriting Assistant")

            st.write(
                "Generate improved professional resume content "
                "using locally running Python NLP techniques. "
                "All suggestions are based on your actual resume."
            )
# Function to improve weak phrases

            def rewrite_resume_text(text):

                replacements = {
                    "worked on": "Developed and implemented",
                    "worked with": "Collaborated with",
                    "responsible for": "Managed and coordinated",
                    "good knowledge of": "Demonstrated strong knowledge of",
                    "familiar with": "Gained practical experience with",
                    "took part in": "Contributed to",
                    "helped": "Supported the development of",
                    "handled": "Managed and executed",
                    "made": "Designed and developed",
                    "did": "Successfully completed",
                    "used": "Utilized",
                    "created": "Designed and developed",
                    "built": "Developed and implemented"
                }

                improved_text = text.strip()

                for weak, strong in replacements.items():

                    pattern = r"\b" + re.escape(weak) + r"\b"

                    improved_text = re.sub(
                        pattern,
                        strong,
                        improved_text,
                        flags=re.IGNORECASE
                    )

                # Improve sentence presentation
                improved_text = re.sub(
                    r"\s+",
                    " ",
                    improved_text
                ).strip()

                # Add professional wording where no weak phrase exists
                if improved_text and improved_text == text.strip():

                    if not re.match(
                        r"^(Developed|Designed|Implemented|Engineered|"
                        r"Created|Built|Automated|Integrated)\b",
                        improved_text,
                        re.IGNORECASE
                    ):
                        improved_text = "Successfully executed " + improved_text[0].lower() + improved_text[1:]

                return improved_text

# 1. Professional Summary Generator

            st.subheader("📝 Professional Summary Generator")

            summary_skills = resume_skills[:8]

            if summary_skills:

                skills_text = ", ".join(summary_skills)

                professional_summary = (
                    f"Aspiring {selected_role} professional "
                    f"with knowledge and skills in {skills_text}. "
                    f"Demonstrates an interest in applying "
                    f"academic knowledge, developing practical "
                    f"abilities, solving real-world problems "
                    f"and contributing effectively to "
                    f"organizational goals. "
                    f"Enthusiastic about continuous learning "
                    f"and professional growth."
                )

            else:

                professional_summary = (
                    f"Aspiring {selected_role} professional "
                    f"with an interest in building relevant "
                    f"knowledge and practical skills. "
                    f"Motivated to apply academic learning, "
                    f"develop professional abilities, "
                    f"solve real-world challenges and "
                    f"contribute positively to an organization."
                )

            st.text_area(
                "Generated Professional Summary",
                value=professional_summary,
                height=130,
                key="career_generated_summary"
            )

           # 2. IMPROVED RESUME SENTENCES
            # --------------------------------------------------

            st.subheader("✍️ Smart Sentence Rewriter")

            resume_lines = [
                line.strip()
                for line in resume_text.splitlines()
                if line.strip()
            ]

            rewrite_candidates = [
                line for line in resume_lines
                if any(
                    phrase in line.lower()
                    for phrase in WEAK_PHRASES
                )
            ]

            rewritten_sentences = []

            if rewrite_candidates:

                for line in rewrite_candidates:

                    improved = rewrite_resume_text(line)

                    if improved != line:

                        rewritten_sentences.append({
                            "Original": line,
                            "Improved": improved
                        })

                if rewritten_sentences:

                    for index, item in enumerate(
                        rewritten_sentences,
                        start=1
                    ):

                        with st.expander(
                            f"Improvement Suggestion {index}"
                        ):

                            st.markdown(
                                "<p style='color:#70449A;"
                                "font-weight:bold;'>"
                                "Original sentence:</p>",
                                unsafe_allow_html=True
                            )

                            st.write(item["Original"])

                            st.markdown(
                                "<p style='color:#60358A;"
                                "font-weight:bold;'>"
                                "Improved sentence:</p>",
                                unsafe_allow_html=True
                            )

                            st.markdown(
                                f"""
                                <p style="
                                    color: #60358A;
                                    font-weight: 600;
                                    margin-top: 5px;
                                ">
                                    {escape(str(item["Improved"]))}
                                </p>
                                """,
                                unsafe_allow_html=True
                            )

                else:

                    st.markdown(
                        """
                        <p style="color:#70449A;">
                            ✓ No sentences requiring automatic rewriting
                            were found.
                        </p>
                        """,
                        unsafe_allow_html=True
                    )

            else:

                st.markdown(
                    """
                    <p style="color:#70449A;">
                        No common weak phrases were found. Your existing
                        wording can still be improved with more specific
                        descriptions.
                    </p>
                    """,
                    unsafe_allow_html=True
                )

# --------------------------------------------------
            # 3. PROJECT DESCRIPTION IMPROVER
            # --------------------------------------------------

            st.subheader("💻 Project Description Improver")

            project_headings = {
                "projects", "project", "academic projects",
                "key projects", "technical projects",
                "personal projects", "professional projects",
                "selected projects", "relevant projects",
                "project work"
            }

            end_headings = {
                "education", "educational qualifications",
                "academic qualifications", "qualification",
                "qualifications", "experience", "work experience",
                "professional experience", "employment",
                "internship", "internships", "skills",
                "technical skills", "certifications",
                "certificates", "achievements", "awards",
                "languages", "interests", "publications",
                "references", "contact", "personal details",
                "profile", "summary", "professional summary",
                "career objective", "objective", "training"
            }

            # Extract Projects section while preserving line breaks
            inside_projects = False
            project_section_lines = []

            for line in resume_lines:

                cleaned = line.strip()
                heading = cleaned.lower().strip(":").strip()

                if heading in project_headings:
                    inside_projects = True
                    continue

                if inside_projects and heading in end_headings:
                    break

                if inside_projects and cleaned:
                    project_section_lines.append(cleaned)

            # Separate projects using their Technologies labels
            project_blocks = []
            current_block = []

            for line in project_section_lines:

                if re.search(r"\btechnologies\s*:", line, re.IGNORECASE):

                    # Keep any text before the Technologies label
                    before_tech = re.split(
                        r"\btechnologies\s*:",
                        line,
                        maxsplit=1,
                        flags=re.IGNORECASE
                    )[0].strip()

                    if before_tech:
                        current_block.append(before_tech)

                    if current_block:
                        project_blocks.append(current_block)
                        current_block = []

                else:
                    current_block.append(line)

            # Add the final project
            if current_block:
                project_blocks.append(current_block)

            detected_projects = []

            for block in project_blocks:

                block = [
                    re.sub(r"^[\s\-•*]+", "", line).strip()
                    for line in block
                    if line.strip()
                ]

                if len(block) < 2:
                    continue

                # First line is the project title
                title = block[0]

                # Preserve ALL remaining description lines
                description = " ".join(block[1:])
                description = re.sub(r"\s+", " ", description).strip()

                if title and description:
                    detected_projects.append({
                        "title": title,
                        "description": description
                    })

            # Display improved project descriptions
            if detected_projects:

                for index, project in enumerate(
                    detected_projects, start=1
                ):

                    improved_project = rewrite_resume_text(
                        project["description"]
                    )

                    st.markdown(
                        f"### Project {index}: {project['title']}"
                    )

                    st.markdown("**Original Description:**")
                    st.write(project["description"])

                    st.markdown(
                        "**Improved Professional Description:**"
                    )
                    st.write(improved_project)

                    st.divider()

            else:

                st.info(
                    "A Projects section was not found, or detailed "
                    "project descriptions could not be identified. "
                    "Add project titles and descriptions to receive "
                    "improvement suggestions."
                )
# 4. Job-Specific Keyword Suggestions

            st.subheader("🎯 Job-Specific Keyword Suggestions")

            if missing_keywords:

                st.write(
                    "These recognized job skills are not currently "
                    "detected in your resume:"
                )

                for skill in missing_keywords:

                    st.markdown(
                        f"""
                        <div style="
                            background-color: #F1ECF7;
                            color: #403451;
                            border: 1px solid #D8CBE8;
                            border-radius: 10px;
                            padding: 12px 16px;
                            margin: 8px 0;
                            font-size: 15px;
                            font-weight: 500;
                        ">
                            Consider mentioning: {escape(str(skill))}
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

                st.caption(
                    "Only add a keyword if you genuinely possess "
                    "that skill or have relevant practical exposure."
                )

            else:

                st.markdown(
                    """
                    <div style="
                        background-color: #EAE4F2;
                        color: #403451;
                        border: 1px solid #D8CBE8;
                        border-radius: 10px;
                        padding: 14px 16px;
                        margin: 8px 0;
                        font-size: 15px;
                    ">
                        All recognized job-description skills
                        were detected in your resume.
                    </div>
                    """,
                    unsafe_allow_html=True
                )

           # 5. COPY-READY RESUME CONTENT
            # --------------------------------------------------

            st.subheader("📋 Copy-Ready Professional Content")

            final_resume_content = (
                "PROFESSIONAL SUMMARY\n\n"
                + professional_summary
                + "\n\n"
                + "TARGET JOB ROLE\n\n"
                + (
                    selected_role
                    if selected_role
                    else "Not identified from job description."
                )
                + "\n\n"
                + "RESUME SKILLS\n\n"
                + (
                    ", ".join(resume_skills)
                    if resume_skills
                    else "No recognized skills detected."
                )
                + "\n\n"
                + "SUGGESTED IMPROVED SENTENCES\n\n"
                + (
                    "\n".join(
                        "- " + item["Improved"]
                        for item in rewritten_sentences
                    )
                    if rewritten_sentences
                    else "No rewritten sentences available."
                )
            )

            st.text_area(
                "Your improved resume content",
                value=final_resume_content,
                height=250,
                key="career_copy_ready_content"
            )

            st.download_button(
                label="📥 Download Improved Resume Content",
                data=final_resume_content,
                file_name="CareerAI_Improved_Resume.txt",
                mime="text/plain"
            )

            st.markdown(
                """
                <p style="
                    color: #70449A;
                    font-weight: 600;
                    margin-top: 10px;
                ">
                    ✓ Smart Resume Rewriting Assistant completed successfully!
                </p>
                """,
                unsafe_allow_html=True
            )

           # --------------------------------------------------
            # CAREER READINESS FEEDBACK
            # --------------------------------------------------

            st.header("🏆 Career Readiness Feedback")

            if skill_match_score >= 80:

                feedback_message = (
                    "Excellent skill alignment! Your detected "
                    "skills closely match this job description."
                )

                feedback_title = "Excellent Alignment"

            elif skill_match_score >= 50:

                feedback_message = (
                    "Good progress! Strengthen your missing skills "
                    "to improve your job alignment."
                )

                feedback_title = "Good Progress"

            else:

                feedback_message = (
                    "Your current skill alignment is low. "
                    "Follow the learning roadmap and improve "
                    "your resume according to the job requirements."
                )

                feedback_title = "Improvement Needed"

            st.markdown(
                f"""
                <div style="
                    background-color: #EDE5F6;
                    border: 1px solid #CBB9DF;
                    border-left: 5px solid #8965AD;
                    border-radius: 12px;
                    padding: 16px;
                    margin: 10px 0;
                ">
                    <h4 style="
                        color: #60358A;
                        margin: 0 0 8px 0;
                    ">
                        {feedback_title}
                    </h4>
                    <p style="
                        color: #403451;
                        margin: 0;
                    ">
                        {escape(feedback_message)}
                    </p>
                </div>
                """,
                unsafe_allow_html=True
            )

            st.caption(
                "Career readiness feedback is based on detected "
                "skills and text similarity. It does not guarantee "
                "employment or selection."
            )

            st.markdown(
                """
                <div style="
                    background-color: #F7F2FC;
                    border: 1px solid #CBB9DF;
                    border-radius: 10px;
                    padding: 13px 15px;
                    margin-top: 12px;
                    color: #60358A;
                    font-weight: 600;
                ">
                    ✓ Your CareerAI analysis is complete!
                </div>
                """,
                unsafe_allow_html=True
            )
# ==========================================
            # RESUME PDF REPORT GENERATOR
            # ==========================================

            st.divider()
            st.header("📄 Download Career Assessment Report")

            report_skills = locals().get(
                "resume_skills",
                locals().get("candidate_skills", [])
            )

            report_matched = locals().get("matched_skills", [])
            report_missing = locals().get("missing_skills", [])

            report_skill_score = locals().get(
                "skill_match_score",
                locals().get("skill_score", 0)
            )

            report_similarity = locals().get("similarity_score", 0)

            report_improvement_score = locals().get(
            "resume_improvement_score", 0)

            report_roles = locals().get("role_recommendations", [])
            report_weekly_plan = locals().get("weekly_plan", {})

            # Create PDF automatically
            report_buffer = BytesIO()

            pdf = SimpleDocTemplate(
                report_buffer,
                pagesize=A4,
                rightMargin=50,
                leftMargin=50,
                topMargin=50,
                bottomMargin=50
            )

            styles = getSampleStyleSheet()
            report_content = []

            report_content.append(
                Paragraph(
                    "CareerAI - Career Assessment Report",
                    styles["Title"]
                )
            )

            report_content.append(Spacer(1, 20))

            report_content.append(
                Paragraph("1. Resume Skills Analysis", styles["Heading2"])
            )

            report_content.append(
                Paragraph(
                    "Detected Skills: " +
                    escape(", ".join(map(str, report_skills))
                           if report_skills else "No skills detected"),
                    styles["BodyText"]
                )
            )

            report_content.append(Spacer(1, 12))

            report_content.append(
                Paragraph("2. Job Matching Analysis", styles["Heading2"])
            )

            report_content.append(
                Paragraph(
                    "Matched Skills: " +
                    escape(", ".join(map(str, report_matched))
                           if report_matched else "None"),
                    styles["BodyText"]
                )
            )

            report_content.append(Spacer(1, 8))

            report_content.append(
                Paragraph(
                    "Missing Skills: " +
                    escape(", ".join(map(str, report_missing))
                           if report_missing else "None"),
                    styles["BodyText"]
                )
            )

            report_content.append(Spacer(1, 12))

            report_content.append(
                Paragraph("3. Assessment Scores", styles["Heading2"])
            )

            report_content.append(
                Paragraph(
                    f"Skill Match Score: {escape(str(report_skill_score))}%",
                    styles["BodyText"]
                )
            )

            report_content.append(
                Paragraph(
                    f"NLP Similarity Score: {escape(str(report_similarity))}",
                    styles["BodyText"]
                )
                        )
            report_content.append(
                Paragraph(
                    f"Resume Improvement Score: {escape(str(report_improvement_score))}%",
                    styles["BodyText"]
                )
)
            report_content.append(Spacer(1, 12))
            
            # 5. PERSONALIZED LEARNING ROADMAP

            report_content.append(
                Paragraph(
                    "5. Personalized Learning Roadmap",
                    styles["Heading2"]
                )
            )

            if report_weekly_plan:

                for week, tasks in report_weekly_plan.items():

                    report_content.append(
                        Paragraph(
                            escape(str(week)),
                            styles["Heading3"]
                        )
                    )

                    if tasks:

                        for task in tasks:

                            report_content.append(
                                Paragraph(
                                    f"<b>Skill:</b> {escape(str(task.get('Skill', 'N/A')))}",
                                    styles["BodyText"]
                                )
                            )

                            report_content.append(
                                Paragraph(
                                    f"<b>Priority:</b> {escape(str(task.get('Priority', 'N/A')))}",
                                    styles["BodyText"]
                                )
                            )

                            report_content.append(
                                Paragraph(
                                    f"<b>Learning Task:</b> {escape(str(task.get('Learning Task', 'N/A')))}",
                                    styles["BodyText"]
                                )
                            )

                            report_content.append(
                                Paragraph(
                                    f"<b>Practical Project:</b> {escape(str(task.get('Project Task', 'N/A')))}",
                                    styles["BodyText"]
                                )
                            )

                            report_content.append(
                                Paragraph(
                                    f'<b>Learning Resource:</b> <link href="{escape(str(task.get("Resource", "")))}">{escape(str(task.get("Resource", "N/A")))}</link>',
                                    styles["BodyText"]
                                )
                            )

                            report_content.append(Spacer(1, 10))

                    else:

                        report_content.append(
                            Paragraph(
                                "Revision, practice and interview preparation.",
                                styles["BodyText"]
                            )
                        )

            else:

                report_content.append(
                    Paragraph(
                        "No personalized learning roadmap available.",
                        styles["BodyText"]
                    )
                )

            report_content.append(Spacer(1, 15))

          # 4. RECOMMENDED JOB ROLES

            report_content.append(
                Paragraph(
                    "6. Recommended Job Roles",
                    styles["Heading2"]
                )
            )

            if report_roles:

                for index, role in enumerate(report_roles, start=1):

                    if isinstance(role, dict):

                        role_name = role.get("Role", "Not specified")
                        compatibility = role.get("Compatibility", "N/A")
                        matched = role.get("Matched Skills", [])
                        missing = role.get("Missing Skills", [])

                        report_content.append(
                            Paragraph(
                                f"<b>{index}. {escape(str(role_name))}</b>",
                                styles["Heading3"]
                            )
                        )

                        report_content.append(
                            Paragraph(
                                f"<b>Compatibility:</b> {escape(str(compatibility))}%",
                                styles["BodyText"]
                            )
                        )

                        report_content.append(
                            Paragraph(
                                "<b>Matched Skills:</b> " +
                                escape(", ".join(map(str, matched))
                                       if matched else "None"),
                                styles["BodyText"]
                            )
                        )

                        report_content.append(
                            Paragraph(
                                "<b>Missing Skills:</b> " +
                                escape(", ".join(map(str, missing))
                                       if missing else "None"),
                                styles["BodyText"]
                            )
                        )

                    else:
                        report_content.append(
                            Paragraph(
                                escape(str(role)),
                                styles["BodyText"]
                            )
                        )

                    report_content.append(Spacer(1, 12))

            else:
                report_content.append(
                    Paragraph(
                        "No job role recommendations available.",
                        styles["BodyText"]
                    )
                )

            report_content.append(Spacer(1, 20))

            report_content.append(
                Paragraph(
                    "Generated by CareerAI - "
                    "AI-Powered Career Intelligence and Job Readiness Assessment System",
                    styles["Italic"]
                )
            )

            pdf.build(report_content)

            report_buffer.seek(0)

            st.download_button(
                label="⬇️ Download CareerAI PDF Report",
                data=report_buffer.getvalue(),
                file_name="CareerAI_Assessment_Report.pdf",
                mime="application/pdf"
            )
        except Exception as e:

            st.error(
                f"An error occurred during analysis: {e}"
            )

# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.markdown(
    """
    <div style="text-align:center;">
        <h4>🎯 CareerAI</h4>
        <p>AI-Powered Career Intelligence and Job Readiness Assessment System</p>
        <p>Developed as an MCA Minor Project by Sweta Yadav</p>
    </div>
    """,
    unsafe_allow_html=True
)