import json
import os
import re
from pathlib import Path
from urllib.parse import urlparse


class LinkedInExtractor:
    """Extract and structure candidate profile information from LinkedIn.

    Supports:
    1. Parsing pre-saved LinkedIn JSON / dictionary payloads (from scrapers/APIs).
    2. Parsing LinkedIn-formatted profile text (such as 'Save to PDF' exports).
    3. Live session-based scraping via `linkedin_scraper` / Playwright if installed
       and configured with session cookies (`session.json` or `li_at`).
    """

    JOB_SKILL_ALIASES = {
        "python": ["python"],
        "sql": ["sql"],
        "machine learning": ["machine learning", "ml", "deep learning", "ai", "nlp", "computer vision"],
        "data analysis": ["data analysis", "analytics", "analysis", "dashboard", "visualization", "reporting", "etl", "power bi", "tableau"],
        "software engineering": ["software engineering", "api", "backend", "frontend", "full stack", "testing", "automation", "system design"],
        "database engineering": ["database", "postgres", "mysql", "mongodb", "warehouse", "data modeling"],
        "cloud & devops": ["docker", "kubernetes", "aws", "azure", "gcp", "devops", "ci/cd", "cloud"],
        "javascript": ["javascript", "typescript", "node.js", "react", "vue", "angular"],
        "java": ["java", "spring", "spring boot"],
        "c++": ["c++"],
        "r": ["r"],
        "project management": ["project management", "scrum", "agile", "jira", "pmp", "product management"],
        "marketing & sales": ["digital marketing", "seo", "semrush", "content marketing", "crm", "hubspot", "sales"],
        "ui/ux design": ["figma", "ui", "ux", "wireframing", "canva", "adobe photoshop"],
    }

    ABILITY_KEYWORDS = {
        "machine learning": ["machine learning", "ml", "deep learning", "ai", "classification", "regression", "forecasting", "neural network"],
        "data analysis": ["data analysis", "analytics", "analysis", "dashboard", "visualization", "reporting", "etl", "sql", "power bi"],
        "software engineering": ["api", "backend", "frontend", "full stack", "testing", "automation", "system design"],
        "database engineering": ["sql", "database", "postgres", "mysql", "warehouse", "data modeling"],
        "cloud & devops": ["docker", "kubernetes", "aws", "azure", "gcp", "devops", "ci", "cd", "cloud"],
        "project management": ["scrum", "agile", "sprint", "roadmap", "stakeholder management"],
        "marketing & growth": ["marketing", "seo", "growth", "campaign", "social media", "crm"],
    }

    @staticmethod
    def _normalize_text(value):
        if not value:
            return ""
        normalized = str(value).lower()
        normalized = normalized.replace("-", " ")
        normalized = re.sub(r"[^a-z0-9\s]", " ", normalized)
        normalized = re.sub(r"\s+", " ", normalized).strip()
        return normalized

    @classmethod
    def _skill_matches(cls, text):
        normalized = cls._normalize_text(text)
        raw_text = str(text or "").lower()
        matches = set()
        for canonical, aliases in cls.JOB_SKILL_ALIASES.items():
            if any(cls._alias_matches(raw_text, normalized, alias) for alias in aliases):
                matches.add(canonical)
        return matches

    @classmethod
    def _alias_matches(cls, raw_text, normalized_text, alias):
        alias_lower = alias.lower()
        if alias_lower in {"c++", "c#"}:
            return bool(re.search(rf"(?<![a-z0-9]){re.escape(alias_lower)}(?![a-z0-9])", raw_text))
        normalized_alias = cls._normalize_text(alias)
        return bool(re.search(rf"\b{re.escape(normalized_alias)}\b", normalized_text))

    @staticmethod
    def _extract_username(linkedin_url):
        if not linkedin_url:
            return None

        target = linkedin_url.full_url if hasattr(linkedin_url, "full_url") else str(linkedin_url).strip()
        parsed = urlparse(target if "://" in target else f"https://{target}")
        netloc = parsed.netloc.lower().removeprefix("www.")
        if "linkedin.com" not in netloc:
            return None

        path_segments = [p for p in parsed.path.strip("/").split("/") if p]
        if "in" in path_segments:
            idx = path_segments.index("in")
            if idx + 1 < len(path_segments):
                username = path_segments[idx + 1]
                if re.fullmatch(r"[A-Za-z0-9\-_%]+", username):
                    return username

        return None

    @staticmethod
    def extract_url_from_text(text):
        if not text:
            return None

        raw_text = str(text)
        # Matches https://www.linkedin.com/in/username
        match = re.search(r"https?://(?:www\.)?linkedin\.com/in/([A-Za-z0-9\-_%]+)", raw_text, re.IGNORECASE)
        if match:
            return f"https://www.linkedin.com/in/{match.group(1)}"

        # Matches linkedin.com/in/username
        match = re.search(r"(?:www\.)?linkedin\.com/in/([A-Za-z0-9\-_%]+)", raw_text, re.IGNORECASE)
        if match:
            return f"https://www.linkedin.com/in/{match.group(1)}"

        return None

    @classmethod
    def _extract_abilities(cls, skills):
        abilities = set()
        normalized_skills = {cls._normalize_text(s) for s in skills if s}
        for ability, keywords in cls.ABILITY_KEYWORDS.items():
            if any(cls._normalize_text(kw) in normalized_skills or any(kw in s for s in normalized_skills) for kw in keywords):
                abilities.add(ability)
        return sorted(abilities)

    @classmethod
    def _extract_job_keywords(cls, job_description):
        if not job_description:
            return []

        text = cls._normalize_text(job_description)
        keywords = []
        for canonical, aliases in cls.JOB_SKILL_ALIASES.items():
            if any(cls._alias_matches(str(job_description).lower(), text, alias) for alias in aliases):
                keywords.append(canonical)
        return sorted(keywords)

    @classmethod
    def _compute_job_compatibility(cls, skills, job_description):
        if not job_description:
            return {
                "score": 0.0,
                "matched_skills": [],
                "missing_skills": [],
            }

        jd_tokens = set(cls._extract_job_keywords(job_description))
        normalized_skills = {str(skill).lower().strip() for skill in skills if skill}

        matched = sorted(
            term for term in jd_tokens
            if term in normalized_skills or any(term in skill or skill in term for skill in normalized_skills)
        )
        missing = sorted(jd_tokens - set(matched))

        if not jd_tokens:
            score = 0.0
        else:
            score = round((len(matched) / len(jd_tokens)) * 100, 1)

        return {
            "score": max(0.0, min(100.0, score)),
            "matched_skills": matched,
            "missing_skills": missing,
        }

    @staticmethod
    def _empty_result(linkedin_url=None):
        return {
            "username": None,
            "profile_url": linkedin_url,
            "headline": "",
            "summary": "",
            "skills": [],
            "abilities": [],
            "experiences": [],
            "education": [],
            "certifications": [],
            "evidence": [],
            "job_compatibility": {
                "score": 0.0,
                "matched_skills": [],
                "missing_skills": [],
            },
        }

    @classmethod
    def extract_from_dict(cls, data: dict, job_description=None):
        """Extract structured fields from a dictionary (e.g., from scraper output or cached JSON)."""
        if not isinstance(data, dict):
            return cls._empty_result()

        profile_url = data.get("profile_url") or data.get("url") or ""
        username = cls._extract_username(profile_url) or data.get("username") or data.get("name")
        headline = data.get("headline") or data.get("title") or ""
        summary = data.get("summary") or data.get("about") or data.get("bio") or ""

        skill_set = set()
        evidence = []

        # 1. Headline & Summary skills
        for text_source, source_name, conf in [
            (headline, "headline", 0.60),
            (summary, "summary", 0.50),
        ]:
            matched = cls._skill_matches(text_source)
            skill_set.update(matched)
            evidence.extend({"skill": s, "source": source_name, "confidence": conf} for s in matched)

        # 2. Raw skills list if provided
        raw_skills = data.get("skills", [])
        if isinstance(raw_skills, list):
            for skill_entry in raw_skills:
                skill_name = skill_entry.get("name") if isinstance(skill_entry, dict) else str(skill_entry)
                matched = cls._skill_matches(skill_name)
                if matched:
                    skill_set.update(matched)
                    evidence.extend({"skill": s, "source": "explicit_skills", "confidence": 0.90} for s in matched)
                elif skill_name.strip():
                    normalized = cls._normalize_text(skill_name)
                    if normalized:
                        skill_set.add(normalized)
                        evidence.append({"skill": normalized, "source": "explicit_skills", "confidence": 0.85})

        # 3. Experiences
        experiences = []
        raw_experiences = data.get("experiences") or data.get("experience") or []
        if isinstance(raw_experiences, list):
            for exp in raw_experiences:
                if not isinstance(exp, dict):
                    continue
                title = exp.get("title") or exp.get("position") or ""
                company = exp.get("company") or exp.get("company_name") or ""
                duration = exp.get("duration") or exp.get("date_range") or exp.get("dates") or ""
                description = exp.get("description") or ""

                exp_skills = cls._skill_matches(f"{title} {description}")
                skill_set.update(exp_skills)
                evidence.extend({
                    "skill": s,
                    "source": "experience",
                    "company": company,
                    "title": title,
                    "confidence": 0.80,
                } for s in exp_skills)

                experiences.append({
                    "title": title,
                    "company": company,
                    "duration": duration,
                    "description": description,
                    "skills_demonstrated": sorted(exp_skills),
                })

        # 4. Education
        education = []
        raw_education = data.get("education") or []
        if isinstance(raw_education, list):
            for edu in raw_education:
                if isinstance(edu, dict):
                    education.append({
                        "institution": edu.get("institution") or edu.get("school") or "",
                        "degree": edu.get("degree") or "",
                        "field_of_study": edu.get("field_of_study") or "",
                        "dates": edu.get("dates") or edu.get("duration") or "",
                    })

        # 5. Certifications
        certifications = []
        raw_certs = data.get("certifications") or data.get("licenses_and_certifications") or []
        if isinstance(raw_certs, list):
            for cert in raw_certs:
                if isinstance(cert, dict):
                    cert_name = cert.get("name") or cert.get("title") or ""
                    issuer = cert.get("issuer") or cert.get("authority") or ""
                    date = cert.get("date") or cert.get("issue_date") or ""
                    cert_skills = cls._skill_matches(cert_name)
                    skill_set.update(cert_skills)
                    evidence.extend({"skill": s, "source": "certification", "name": cert_name, "confidence": 0.85} for s in cert_skills)
                    certifications.append({"name": cert_name, "issuer": issuer, "date": date})

        normalized_skills = sorted({s for s in skill_set if s})
        abilities = cls._extract_abilities(normalized_skills)
        compatibility = cls._compute_job_compatibility(normalized_skills, job_description)

        return {
            "username": username,
            "profile_url": profile_url or f"https://www.linkedin.com/in/{username}" if username else None,
            "headline": headline,
            "summary": summary,
            "skills": normalized_skills,
            "abilities": abilities,
            "experiences": experiences,
            "education": education,
            "certifications": certifications,
            "evidence": evidence,
            "job_compatibility": compatibility,
        }

    @classmethod
    def extract_from_session(cls, linkedin_url, session_file=None, session_cookie=None, job_description=None):
        """Scrape profile using `linkedin_scraper` or Playwright if available with session cookies.

        Requires `linkedin_scraper` installed and a valid session:
        - `session_file`: Path to saved session JSON (e.g. from `linkedin_scraper.BrowserManager`).
        - `session_cookie`: String value of the active `li_at` cookie.
        """
        username = cls._extract_username(linkedin_url)
        if not username:
            return cls._empty_result(linkedin_url)

        try:
            import asyncio
            from linkedin_scraper import BrowserManager, PersonScraper

            async def _run_scrape():
                async with BrowserManager() as browser:
                    if session_file and Path(session_file).exists():
                        await browser.load_session(str(session_file))
                    elif session_cookie:
                        await browser.context.add_cookies([
                            {
                                "name": "li_at",
                                "value": session_cookie,
                                "domain": ".www.linkedin.com",
                                "path": "/",
                            }
                        ])

                    scraper = PersonScraper(browser.page)
                    person = await scraper.scrape(linkedin_url)
                    return person

            try:
                loop = asyncio.get_event_loop()
                if loop.is_running():
                    import concurrent.futures
                    with concurrent.futures.ThreadPoolExecutor() as executor:
                        person = executor.submit(lambda: asyncio.run(_run_scrape())).result()
                else:
                    person = loop.run_until_complete(_run_scrape())
            except RuntimeError:
                person = asyncio.run(_run_scrape())

            # Convert Pydantic or Person object to dictionary
            raw_dict = person.model_dump() if hasattr(person, "model_dump") else (
                person.dict() if hasattr(person, "dict") else dict(person)
            )
            raw_dict["profile_url"] = linkedin_url
            return cls.extract_from_dict(raw_dict, job_description=job_description)

        except ImportError:
            # linkedin_scraper library is not installed
            result = cls._empty_result(linkedin_url)
            result["username"] = username
            result["notes"] = "linkedin_scraper library is not installed. To use live scraping, run: pip install linkedin_scraper playwright"
            return result
        except Exception as e:
            # Fallback on any runtime network / auth error
            result = cls._empty_result(linkedin_url)
            result["username"] = username
            result["error"] = str(e)
            return result

    @classmethod
    def extract(cls, target, job_description=None, session_file=None, session_cookie=None):
        """Unified extraction entrypoint.

        target can be:
        - dict: pre-loaded profile data
        - str: LinkedIn URL (or resume text containing a LinkedIn link)
        """
        if isinstance(target, dict):
            return cls.extract_from_dict(target, job_description=job_description)

        if not target:
            return cls._empty_result()

        target_str = str(target).strip()
        url = cls.extract_url_from_text(target_str) or (
            target_str if cls._extract_username(target_str) else None
        )

        if not url:
            return cls._empty_result()

        if session_file or session_cookie:
            return cls.extract_from_session(
                url,
                session_file=session_file,
                session_cookie=session_cookie,
                job_description=job_description,
            )

        # Standard URL without live session credentials returns structured container
        username = cls._extract_username(url)
        res = cls._empty_result(url)
        res["username"] = username
        return res
