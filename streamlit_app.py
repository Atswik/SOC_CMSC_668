"""Small local interface for the resume-to-job matching API."""

from html import escape

import httpx
import streamlit as st


API_URL = "http://127.0.0.1:8000"


def apply_style() -> None:
    st.html(
        """
        <style>
            :root {
                --role-ink: #172321;
                --role-muted: #50625d;
                --role-line: #dce5e0;
                --role-accent: #285951;
            }
            .block-container { max-width: 1160px; padding-top: 4.75rem; padding-bottom: 4rem; }
            .st-key-masthead {
                border-bottom: 1px solid var(--role-line);
                padding-bottom: 1.5rem;
                margin-bottom: 0.65rem;
            }
            .st-key-masthead h1 {
                font-size: clamp(2.15rem, 5vw, 3.65rem);
                letter-spacing: -0.055em;
                line-height: 1.05;
                padding: 0;
            }
            .st-key-masthead p { color: var(--role-muted); font-size: 1.08rem; }
            [data-testid="stCaptionContainer"] { opacity: 1; }
            [data-testid="stCaptionContainer"] p { color: var(--role-muted); }
            .st-key-resume_panel, .st-key-empty_matches, [class*="st-key-job_card_"] {
                background: #fff;
                border: 1px solid var(--role-line) !important;
                border-radius: 18px;
                padding: 1.2rem;
                box-shadow: 0 2px 8px #17232108;
            }
            .st-key-resume_panel [data-testid="stFileUploaderDropzone"] {
                background: #f4f7f5;
                border: 1px dashed #a2b6ac;
                border-radius: 12px;
            }
            .st-key-resume_panel h2 { font-size: 1.42rem; letter-spacing: -.025em; }
            .st-key-empty_matches {
                min-height: 15rem;
                justify-content: center;
                background: #f0f4f1;
                padding: clamp(1.25rem, 5vw, 3rem);
            }
            .st-key-empty_matches p { color: var(--role-muted); max-width: 34ch; }
            [class*="st-key-job_card_"][class*="_saved"] {
                border-color: #a8c8b6 !important;
                background: #f8fbf9;
            }
            [class*="st-key-job_card_"][class*="_applied"] {
                border-color: #a9bcb3 !important;
                background: #f2f6f3;
            }
            .job-heading {
                display: flex;
                align-items: flex-start;
                justify-content: space-between;
                flex-wrap: wrap;
                gap: .75rem 1rem;
            }
            .job-identity { flex: 1 1 12rem; min-width: 0; overflow-wrap: anywhere; }
            .job-heading .job-title {
                color: var(--role-ink);
                font-size: 1.24rem;
                font-weight: 650;
                letter-spacing: -.025em;
                line-height: 1.25;
                margin: 0;
                padding: 0;
            }
            .job-meta { color: var(--role-muted); font-size: .92rem; margin-top: .32rem; }
            .job-status {
                display: inline-block;
                margin-top: .65rem;
                padding: .2rem .55rem;
                border-radius: 999px;
                background: #deeee3;
                color: #27583f;
                font-size: .78rem;
                font-weight: 600;
            }
            .job-status.applied { background: #dce9e1; color: #24523b; }
            .job-score {
                display: grid;
                background: #edf4ef;
                color: #244c43;
                border-radius: 10px;
                padding: .36rem .65rem;
                font-size: .76rem;
                line-height: 1.3;
                text-align: center;
            }
            .job-score strong { font-size: 1.2rem; font-variant-numeric: tabular-nums; }
            .stButton button, .stLinkButton a { border-radius: 9px; }
            .stLinkButton a { color: var(--role-accent); font-weight: 600; }
            [class*="st-key-review_panel_"] {
                border-left: 2px solid #abc6b8;
                padding: .5rem 0 .5rem .9rem;
                margin: .35rem 0;
            }
            [data-testid="stPopoverButton"] {
                border: 0;
                background: transparent;
                padding-inline: 0;
                color: var(--role-accent);
                text-decoration: underline;
                text-underline-offset: .18em;
            }
            [data-testid="stPopoverButton"] [aria-hidden="true"] { display: none; }
            [data-testid="stPopoverBody"] [data-testid="stText"] { font-family: inherit; }
            @media (max-width: 820px) {
                .block-container { padding-top: 3.5rem; }
                .st-key-workspace [data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"]) {
                    flex-direction: column;
                    gap: 1.5rem;
                }
                .st-key-workspace [data-testid="stColumn"] { width: 100% !important; flex: 1 1 auto !important; }
            }
        </style>
        """
    )


def match_resume(filename: str, content: bytes, client: httpx.Client, method: str = "semantic", us_only: bool = False) -> tuple[dict, list[dict]]:
    profile_response = client.post("/profile", files={"file": (filename, content)})
    profile_response.raise_for_status()
    profile = profile_response.json()

    matches_response = client.post("/recommend", json=profile, params={"method": method, "us_only": us_only})
    matches_response.raise_for_status()
    return profile, matches_response.json()["matches"]


def load_saved_jobs() -> tuple[list[dict], bool]:
    try:
        with httpx.Client(base_url=API_URL, timeout=5) as client:
            response = client.get("/jobs/saved")
            response.raise_for_status()
        return response.json(), True
    except (httpx.HTTPError, ValueError):
        return [], False


def update_saved_job(job: dict, bookmarked: bool, applied: bool) -> None:
    try:
        with httpx.Client(base_url=API_URL, timeout=10) as client:
            response = client.put("/jobs/saved", json={"job": job, "bookmarked": bookmarked, "applied": applied})
            response.raise_for_status()
        st.rerun()
    except httpx.HTTPError:
        st.error("Could not update this job. Check that the local API is running.")


def clear_results() -> None:
    for key in list(st.session_state):
        if key in {"profile", "matches", "method"} or key.startswith(("explain-", "tips-", "review-")):
            del st.session_state[key]


def resume_panel() -> None:
    with st.container(key="resume_panel", border=True):
        st.header("Upload your resume", anchor=False)
        uploaded = st.file_uploader(
            "Resume (PDF or DOCX)",
            type=["pdf", "docx"],
            accept_multiple_files=False,
            label_visibility="collapsed",
            on_change=clear_results,
        )
        us_only = st.toggle("US jobs only", help="Include listings that explicitly name the United States or US.")
        with st.expander("Ranking options"):
            ranking_label = st.radio(
                "Rank by",
                ("Semantic similarity", "Semantic + skill signals (experimental)"),
                help="Skill signals give a small tie-breaking boost when both texts mention the same recognized skills.",
            )
        if st.button("Find matching jobs", type="primary", width="stretch", disabled=uploaded is None):
            if uploaded.size > 10 * 1024 * 1024:
                st.error("Choose a resume that is 10 MB or smaller.")
            else:
                try:
                    with st.spinner("Finding matches…"), httpx.Client(base_url=API_URL, timeout=60) as client:
                        method = "hybrid" if ranking_label.startswith("Semantic +") else "semantic"
                        profile, matches = match_resume(uploaded.name, uploaded.getvalue(), client, method, us_only)
                    clear_results()
                    st.session_state.update(profile=profile, matches=matches, method=method)
                except httpx.HTTPStatusError as error:
                    st.error(f"The service could not process this resume: {error.response.text}")
                except httpx.RequestError:
                    st.error("The matching service is offline. Start the local API and try again.")
        st.caption("Processed on this device. Common emails and U.S. phone numbers are removed before matching.")

    if "profile" in st.session_state:
        profile = st.session_state["profile"]
        with st.expander("Review extracted resume"):
            if profile["skills"]:
                st.caption("Detected skills: " + ", ".join(profile["skills"]))
            st.text_area("Extracted resume text", profile["redacted_text"], height=240, disabled=True)


def request_review(action: str, profile: dict, job: dict) -> None:
    result_key = f"{action}-{job['id']}-result"
    if result_key not in st.session_state:
        endpoint, message = {
            "explain": ("/review/match", "Reviewing the resume and job description…"),
            "tips": ("/review/tips", "Analyzing resume to find improvements…"),
        }[action]
        try:
            with st.spinner(message), httpx.Client(base_url=API_URL, timeout=180) as client:
                response = client.post(endpoint, json={"profile": profile, "job": job})
                response.raise_for_status()
            st.session_state[result_key] = response.json()
        except (httpx.HTTPError, ValueError):
            st.session_state[result_key] = ({"matches": [], "gaps_to_review": [],
                "takeaway": "No verified explanation is available right now. Review the full job description.",
                "limited": True, "unavailable": True} if action == "explain" else
                {"tips": [], "unavailable": True})
    st.session_state[f"review-{job['id']}"] = action


def show_evidence(point: dict) -> None:
    if point.get("resume_evidence"):
        label = "Resume"
        if point.get("resume_evidence_level") == "semantic_support":
            label = "Resume (related excerpt)"
        st.text(f"{label}: “{point['resume_evidence']}”")
    st.text(f"Job: “{point['job_evidence']}”")


def show_explanation(explanation: dict) -> None:
    st.markdown("#### Match explanation")
    st.write(explanation["takeaway"])
    if explanation.get("limited"):
        st.caption("Points marked unverified need a source check." if not explanation.get("unavailable")
                   else "Local review unavailable. You can try again.")
    for label, points, unverified in (
        ("What aligns", explanation["matches"], explanation.get("unverified_matches", [])),
        ("Gaps to review", explanation["gaps_to_review"], explanation.get("unverified_gaps_to_review", [])),
    ):
        if points or unverified:
            st.markdown(f"**{label}**")
            for point in points:
                st.write(point["summary"])
            for summary in unverified:
                st.write(f"{summary} (unverified)")
    if explanation["matches"] or explanation["gaps_to_review"]:
        with st.popover("View source evidence", type="tertiary"):
            for number, point in enumerate(explanation["matches"], 1):
                st.caption(f"Match {number}")
                show_evidence(point)
            for number, point in enumerate(explanation["gaps_to_review"], 1):
                st.caption(f"Gap to review {number}")
                show_evidence(point)


def show_tips(result: dict) -> None:
    st.markdown("#### Resume tips")
    tips = result["tips"]
    if not tips:
        st.write("Resume tips are unavailable right now." if result.get("unavailable")
                 else "No specific improvement surfaced for this role.")
        return
    for tip in tips:
        st.write(tip["recommendation"])
    with st.popover("View source evidence", type="tertiary"):
        for number, tip in enumerate(tips, 1):
            st.caption(f"Suggestion {number}")
            show_evidence(tip)


def job_card(rank: int, match: dict, profile: dict, saved: dict[tuple[str, str], dict]) -> None:
    job = match["job"]
    job_id = job["id"]
    state = saved.get((job["source"], job_id), {})
    bookmarked = state.get("bookmarked", False)
    applied = state.get("applied", False)
    metadata = " · ".join(value for value in (job["company"], job["location"]) if value)
    status = ('<span class="job-status applied">Applied · Hidden from future searches</span>' if applied
              else '<span class="job-status">Saved for later</span>' if bookmarked else "")
    card_state = "applied" if applied else "saved" if bookmarked else "new"
    with st.container(key=f"job_card_{rank}_{card_state}", border=True):
        st.markdown(
            f'<div class="job-heading">'
            f'<div class="job-identity"><h3 class="job-title">{rank}. {escape(job["title"])}</h3>'
            f'<div class="job-meta">{escape(metadata)}</div>{status}</div>'
            # f'<div class="job-score"><span>Similarity</span><strong>{match["semantic_score"]:.3f}</strong></div>'
            f'</div>',
            unsafe_allow_html=True,
        )
        if match["matched_skills"]:
            st.caption("Matched skills: " + ", ".join(match["matched_skills"]))

        with st.container(horizontal=True, gap="small"):
            if st.button("Saved" if applied and bookmarked else ("Remove saved" if bookmarked else "Save job"),
                         key=f"save-{job['source']}-{job_id}", disabled=applied):
                update_saved_job(job, not bookmarked, False)
            if st.button("Undo applied" if applied else "Mark applied", key=f"apply-{job['source']}-{job_id}"):
                update_saved_job(job, bookmarked, not applied)
        with st.container(horizontal=True, gap="small"):
            explain = st.button("Explain this match", key=f"explain-{job_id}")
            tips = st.button("Tips to improve", key=f"tips-{job_id}")
            url = job["source_url"]
            if url.startswith(("https://", "http://")):
                st.link_button("Open job listing ↗", url, type="tertiary")
        if explain:
            request_review("explain", profile, job)
        if tips:
            request_review("tips", profile, job)

        if action := st.session_state.get(f"review-{job_id}"):
            result = st.session_state[f"{action}-{job_id}-result"]
            with st.container(key=f"review_panel_{rank}"):
                if result.get("unavailable") and st.button("Try again", key=f"retry-{action}-{job_id}"):
                    del st.session_state[f"{action}-{job_id}-result"]
                    request_review(action, profile, job)
                    result = st.session_state[f"{action}-{job_id}-result"]
                if action == "explain":
                    show_explanation(result)
                else:
                    show_tips(result)
        with st.expander("Read job description"):
            st.text_area("Job description", job["description"], height=240, disabled=True, key=f"description-{rank}", label_visibility="collapsed")


def results_panel(saved: dict[tuple[str, str], dict]) -> None:
    if "matches" not in st.session_state:
        with st.container(key="empty_matches"):
            st.header("Your matches will appear here", anchor=False)
            st.write("Upload a resume to compare it with job descriptions and explore the closest matches.")
        return
    matches = st.session_state["matches"]
    if not matches:
        st.header("No matches found", anchor=False)
        st.write("Check your extracted resume text, or try another file.")
        return
    st.header("Top match" if len(matches) == 1 else f"Top {len(matches)} matches", anchor=False)
    # st.caption("Similarity measures how closely the resume and job description align in meaning. Check the job requirements to assess fit.")
    st.caption("Clear minimum experience requirements are checked against the experience documented in your resume.")
    if st.session_state["method"] == "hybrid":
        st.caption("Ranked by semantic similarity with a small boost for shared skills.")
    for rank, match in enumerate(matches, 1):
        job_card(rank, match, st.session_state["profile"], saved)


def saved_jobs_panel(saved: list[dict], available: bool, applied: bool = False) -> None:
    label = "Applied jobs" if applied else "Saved jobs"
    if not available:
        st.info(f"Start the local API to view {label.lower()}.")
    elif not saved:
        st.header(f"No {label.lower()} yet", anchor=False)
        st.write("Mark a job as applied to track it here." if applied else "Save a match to keep it here for later.")
    else:
        st.header(label, anchor=False)
        for number, state in enumerate(saved):
            job = state["job"]
            with st.container(key=f"{'applied' if applied else 'saved'}_card_{number}", border=True):
                st.markdown(f"**{escape(job['title'])}**")
                st.caption(" · ".join(value for value in (job["company"], job["location"]) if value))
                if applied:
                    st.caption("Applied · Hidden from future searches")
                with st.container(horizontal=True, gap="small"):
                    if job["source_url"].startswith(("https://", "http://")):
                        st.link_button("Open listing ↗", job["source_url"], type="tertiary")
                    if st.button("Undo applied" if applied else "Mark applied",
                                 key=f"{'applied' if applied else 'saved'}-apply-{job['source']}-{job['id']}"):
                        update_saved_job(job, state["bookmarked"], not applied)
                    if not applied and st.button("Remove saved", key=f"saved-remove-{job['source']}-{job['id']}"):
                        update_saved_job(job, False, False)


def main() -> None:
    st.set_page_config(page_title="Role Match", layout="wide", initial_sidebar_state="collapsed")
    apply_style()
    with st.container(key="masthead"):
        st.title("Semantic Resume-to-Job Matching", anchor=False)
        st.write("Find relevant job listings and see where your resume aligns.")
    with st.container(key="workspace"):
        setup, results = st.columns([1, 2], gap="large")
        with setup:
            resume_panel()
        with results:
            jobs, available = load_saved_jobs()
            by_job = {(state["job"]["source"], state["job"]["id"]): state for state in jobs}
            saved = [state for state in jobs if state["bookmarked"] and not state["applied"]]
            applied = [state for state in jobs if state["applied"]]
            matches_tab, saved_tab, applied_tab = st.tabs(
                ["Matches", f"Saved jobs ({len(saved)})", f"Applied jobs ({len(applied)})"]
            )
            with matches_tab:
                results_panel(by_job)
            with saved_tab:
                saved_jobs_panel(saved, available)
            with applied_tab:
                saved_jobs_panel(applied, available, applied=True)


if __name__ == "__main__":
    main()
