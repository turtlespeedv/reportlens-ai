"""ReportLens AI — 4 permanent reports + private session PDF/CSV chat."""
from __future__ import annotations

import logging
import os
from contextlib import closing
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / '.env')

from src.document_routing import AUTO, COMPARE, catalog, select_docs
from src.clarification import complete_company_question
from src.conversation_context import resolve_followup_question
from src.upload_policy import plan_session_uploads
from src.session_utils import clear_conversation, clear_private_uploads
from src.response_safety import safe_answer_error

from src.fast_rag import (
    DB_PATH, MAX_UPLOADS, PDF_LIMIT, CSV_LIMIT, TOTAL_UPLOAD_LIMIT,
    connect_database, list_documents, pdf_chunks, csv_chunks,
    store_document, delete_document, generate_answer,
)

st.set_page_config(page_title='Ragger', page_icon='✦', layout='wide')
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');

:root {
    --ragger-ink: #172033;
    --ragger-muted: #68738a;
    --ragger-purple: #6c4bf4;
    --ragger-purple-dark: #4d32c7;
    --ragger-cyan: #43d9cf;
    --ragger-surface: #ffffff;
    --ragger-border: #e7e9f2;
}

html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
h1, h2, h3 { font-family: 'Space Grotesk', sans-serif !important; color: var(--ragger-ink); }
[data-testid="stAppViewContainer"] { background: #f7f8fc; }
[data-testid="stHeader"] { background: transparent; }
[data-testid="stSidebar"] { background: #171b2e; border-right: 0; }
[data-testid="stSidebar"] * { color: #eef0ff; }
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { color: #b9bfd8; }
[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] { background: #222742; border: 1px dashed #596080; }
[data-testid="stSidebar"] .stButton > button { background: #2a3152; color: #fff; border: 1px solid #485277; }
[data-testid="stSidebar"] .stButton > button:hover { border-color: var(--ragger-cyan); color: var(--ragger-cyan); }
[data-testid="stSidebar"] [data-testid="stRadio"] label p { color: #d9ddf2; }
[data-testid="stSidebar"] [data-testid="stSelectbox"] div[data-baseweb="select"] > div { background: #222742; border-color: #485277; }
.ragger-brand { padding: 0.35rem 0 1.25rem; }
.ragger-mark { display: inline-flex; width: 2.4rem; height: 2.4rem; align-items: center; justify-content: center; border-radius: 0.8rem; background: linear-gradient(135deg, var(--ragger-cyan), var(--ragger-purple)); color: #fff; font-size: 1.35rem; font-weight: 700; box-shadow: 0 8px 24px rgba(67, 217, 207, .18); }
.ragger-wordmark { margin-left: .65rem; color: #fff; font-family: 'Space Grotesk', sans-serif; font-size: 1.45rem; font-weight: 700; vertical-align: middle; }
.hero { padding: 2.2rem 2.35rem 2rem; margin: .5rem 0 1.3rem; border-radius: 1.5rem; background: radial-gradient(circle at 90% 0%, rgba(67,217,207,.28), transparent 31%), linear-gradient(135deg, #1d2542 0%, #352579 58%, #6744ee 100%); color: #fff; box-shadow: 0 18px 45px rgba(42, 35, 103, .18); }
.hero-author { margin-bottom: 1.35rem; color: #fff; font-family: 'Space Grotesk', sans-serif; font-size: 1.25rem; font-weight: 600; letter-spacing: .01em; }
.hero h1 { margin: 0; color: #fff !important; font-size: clamp(2.5rem, 5vw, 4.7rem); letter-spacing: -.07em; line-height: .98; }
.hero p { max-width: 660px; margin: 1rem 0 0; color: #dce1ff; font-size: 1.05rem; line-height: 1.6; }
.hero-kicker { margin-bottom: .8rem; color: var(--ragger-cyan); font-size: .74rem; font-weight: 700; letter-spacing: .16em; text-transform: uppercase; }
.hero-chip { display: inline-block; margin-top: 1.4rem; padding: .42rem .75rem; border: 1px solid rgba(255,255,255,.25); border-radius: 99px; color: #fff; font-size: .78rem; }
.section-label { margin: 1.35rem 0 .55rem; color: var(--ragger-purple-dark); font-size: .75rem; font-weight: 700; letter-spacing: .12em; text-transform: uppercase; }
[data-testid="stChatMessage"] { border: 1px solid var(--ragger-border); border-radius: 1rem; background: var(--ragger-surface); box-shadow: 0 5px 18px rgba(29, 37, 66, .04); }
[data-testid="stChatInput"] { background: #fff; border: 1px solid #d9dced; border-radius: 1rem; box-shadow: 0 10px 28px rgba(29, 37, 66, .09); }
.stAlert { border-radius: .9rem; }
</style>
""", unsafe_allow_html=True)
logging.basicConfig(level=logging.INFO, format='%(asctime)s | %(levelname)s | %(message)s')
log = logging.getLogger('reportlens')


def get_api_key():
    try:
        return st.secrets.get('GROQ_API_KEY') or os.getenv('GROQ_API_KEY', '')
    except Exception:
        return os.getenv('GROQ_API_KEY', '')


def get_model_name():
    """Allow Cloud secrets to configure Groq while retaining local .env support."""
    default = os.getenv('GROQ_MODEL', 'openai/gpt-oss-20b')
    try:
        return st.secrets.get('GROQ_MODEL') or default
    except Exception:
        return default


if 'private_index' not in st.session_state:
    st.session_state.private_index = connect_database()
if 'messages' not in st.session_state:
    st.session_state.messages = []
if 'pending_question' not in st.session_state:
    st.session_state.pending_question = None
if 'notice' not in st.session_state:
    st.session_state.notice = None
if 'upload_errors' not in st.session_state:
    st.session_state.upload_errors = []
if 'awaiting_company_question' not in st.session_state:
    st.session_state.awaiting_company_question = None

reference_exists = DB_PATH.is_file()
reference_docs = []
if reference_exists:
    try:
        with closing(connect_database(DB_PATH, readonly=True)) as ref:
            reference_docs = list_documents(ref)
    except Exception as e:
        st.error(f'Permanent index could not be opened: {e}')
        reference_exists = False

uploaded_docs = list_documents(st.session_state.private_index)

with st.sidebar:
    st.markdown('<div class="ragger-brand"><span class="ragger-mark">✦</span><span class="ragger-wordmark">Ragger</span></div>', unsafe_allow_html=True)
    st.caption('Evidence-first answers from your documents')
    st.subheader(f'Library · {len(reference_docs)}/4 reports')
    if reference_docs:
        with st.expander('See permanent annual reports', expanded=False):
            for item in reference_docs:
                st.caption(f"📘 {item['filename']} — {item['page_count']} pages")
    else:
        st.warning('Permanent reports are not indexed yet.')
        st.code('python -m scripts.build_permanent', language='powershell')

    st.divider()
    st.subheader(f'Your uploads · {len(uploaded_docs)}/{MAX_UPLOADS}')
    uploads = st.file_uploader(
        'Drop a PDF or CSV', type=['pdf', 'csv'],
        accept_multiple_files=True,
        help='Up to 5 session files; PDFs ≤20 MiB and ≤500 pages; CSVs ≤10 MiB; 50 MiB total.',
    )
    if st.button('✦ Add to Ragger', disabled=not uploads, use_container_width=True):
        plan = plan_session_uploads(uploads, uploaded_docs)
        st.session_state.upload_errors = list(plan.errors)
        if plan.duplicates:
            st.info(f'{plan.duplicates} duplicate upload(s) skipped.')
        if not plan.candidates and not plan.errors and not plan.duplicates:
            st.info('No eligible files selected.')
        for candidate in plan.candidates:
            name, data, kind = candidate.filename, candidate.data, candidate.kind
            bar = st.progress(0.0, text=f'Extracting {name}...')
            try:
                if kind == 'pdf':
                    count, chunks = pdf_chunks(
                        data, progress=lambda x: bar.progress(x, text=f'Reading {name}: {x:.0%}'))
                else:
                    count, chunks = csv_chunks(
                        data, progress=lambda x: bar.progress(x, text=f'Reading {name}: {x:.0%}'))
                bar.progress(1.0, text=f'Indexing {name}...')
                stored = store_document(
                    st.session_state.private_index, candidate.doc_id, name, kind,
                    count, len(data), chunks)
                st.session_state.notice = (
                    f'Indexed {name}: {count} pages/rows; {stored} searchable chunks.')
                log.info(st.session_state.notice)
            except Exception as exc:
                log.exception('Failed to index %s', name)
                message = f'{name}: {exc}'
                st.session_state.upload_errors.append(message)
            finally:
                bar.empty()
        if plan.candidates:
            st.rerun()

    if st.session_state.notice:
        st.success(st.session_state.notice)
        st.session_state.notice = None
    if st.session_state.upload_errors:
        for error in st.session_state.upload_errors:
            st.error(error)
        st.session_state.upload_errors = []

    uploaded_docs = list_documents(st.session_state.private_index)
    for item in uploaded_docs:
        left, right = st.columns([5, 1])
        left.caption(f"{item['filename']} — {item['page_count']} {'pages' if item['kind']=='pdf' else 'rows'}")
        if right.button('✕', key='remove_' + item['doc_id'], help='Remove this session file'):
            delete_document(st.session_state.private_index, item['doc_id'])
            clear_conversation(st.session_state)
            st.rerun()

    if uploaded_docs and st.button('Clear uploads', use_container_width=True):
        clear_private_uploads(st.session_state)
        st.rerun()

    if st.button('Start fresh chat', use_container_width=True):
        clear_conversation(st.session_state)
        st.rerun()

    st.divider()
    st.caption('SEARCH SCOPE')
    scope = st.radio('Search in', ['All available documents', 'Permanent reports only', 'My uploads only'], index=0)
    groups = catalog(reference_docs, uploaded_docs,
                     include_permanent=scope != 'My uploads only',
                     include_uploads=scope != 'Permanent reports only')
    options = [AUTO] + list(groups)
    if len(groups) > 1:
        options.append(COMPARE)
    company_selection = st.selectbox('Focus company / file', options=options,
                                    help='In Auto mode, an unnamed company question asks for clarification rather than mixing reports.')
    st.caption('The reference library persists. Your uploads and chats stay private to this session.')

st.markdown("""
<section class="hero">
    <div class="hero-author">Made by Jiya Tiwari</div>
    <div class="hero-kicker">Document intelligence · grounded in evidence</div>
    <h1>Ragger</h1>
    <p>Ask sharper questions. Get answers that show their work. Ragger searches your reports and CSVs, keeps conversations on track, and brings every claim back to a source.</p>
</section>
""", unsafe_allow_html=True)
st.markdown('<div class="section-label">Workspace status</div>', unsafe_allow_html=True)

active_permanent = reference_exists and bool(reference_docs) and scope != 'My uploads only'
active_private = bool(uploaded_docs) and scope != 'Permanent reports only'
ready = active_permanent or active_private
if ready:
    st.success(f"Ragger is ready · {len(reference_docs) if active_permanent else 0} library report(s) + {len(uploaded_docs) if active_private else 0} private upload(s).")
else:
    st.info('Add a PDF or CSV, or index the permanent library, to start chatting with Ragger.')

if not get_api_key():
    st.warning('Add GROQ_API_KEY to your .env file or Streamlit Secrets to enable answers.')

for msg in st.session_state.messages:
    with st.chat_message(msg['role']):
        st.markdown(msg['content'])
        if msg.get('sources'):
            with st.expander('Evidence and citations'):
                for s in msg['sources']:
                    st.markdown(f"**[{s['id']}] {s['filename']} — {s['location']}**")
                    st.caption(s['excerpt'])

question = st.chat_input('Ask Ragger about your reports or CSVs...', disabled=not ready)
if question and question.strip():
    st.session_state.messages.append({'role':'user', 'content':question.strip(), 'sources':[]})
    st.session_state.pending_question = question.strip()
    st.rerun()

if st.session_state.pending_question:
    pending = st.session_state.pending_question
    st.session_state.pending_question = None
    # If the last turn asked for a company, 'Infosys' must complete the
    # ORIGINAL question instead of becoming a new topic about Infosys.
    original_intent = st.session_state.awaiting_company_question
    effective_question = complete_company_question(pending, original_intent, groups) or pending
    st.session_state.awaiting_company_question = None
    history = st.session_state.messages[:-1]
    # Resolve referential follow-ups before company routing AND retrieval.
    # Previous assistant replies supply intent, never source financial figures.
    effective_question = resolve_followup_question(effective_question, history, groups)
    with st.chat_message('assistant'):
        try:
            with st.spinner('Searching evidence and generating an answer...'):
                allowed_ids, clarification, company = select_docs(
                    effective_question, groups, company_selection, history
                )
                if clarification:
                    # Remember this question until the next user's company-only reply.
                    if clarification.startswith('Which company or file'):
                        st.session_state.awaiting_company_question = effective_question
                    result = {'answer': clarification, 'sources': []}
                else:
                    reference_connection = connect_database(DB_PATH, readonly=True) if active_permanent else None
                    try:
                        result = generate_answer(
                            effective_question, reference_connection,
                            st.session_state.private_index if active_private else None,
                            history, get_api_key(), get_model_name(),
                            allowed_doc_ids=allowed_ids, company_scope=company)
                    finally:
                        if reference_connection:
                            reference_connection.close()
            st.session_state.messages.append({'role':'assistant', 'content':result['answer'], 'sources':result['sources']})
            st.rerun()
        except Exception as exc:
            log.exception('Answer generation failed')
            message = safe_answer_error(exc)
            st.error(message)
            st.session_state.messages.append({'role':'assistant','content':message,'sources':[]})
