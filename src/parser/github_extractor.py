import json
import os
import re
from urllib.error import HTTPError
from urllib.parse import urlparse
from urllib.request import Request, urlopen


class GitHubExtractor:
    """Extract technical profile information from a candidate GitHub account."""

    JOB_SKILL_ALIASES = {
        "python": ["python"],
        "sql": ["sql"],
        "machine learning": ["machine learning", "ml", "deep learning", "ai"],
        "data analysis": ["data analysis", "analytics", "analysis", "dashboard", "visualization", "reporting", "etl"],
        "software engineering": ["api", "backend", "frontend", "full stack", "testing", "automation", "system design"],
        "database engineering": ["database", "postgres", "mysql", "warehouse", "data modeling"],
        "cloud & devops": ["docker", "kubernetes", "aws", "azure", "gcp", "devops", "ci/cd", "cloud"],
        "javascript": ["javascript", "typescript", "node.js", "react"],
        "java": ["java"],
        "c++": ["c++"],
        "r": ["r"],
    }

    ABILITY_KEYWORDS = {
        "machine learning": ["machine learning", "ml", "deep learning", "ai", "classification", "regression", "forecasting", "neural network"],
        "data analysis": ["data analysis", "analytics", "analysis", "dashboard", "visualization", "reporting", "etl", "sql"],
        "software engineering": ["api", "backend", "frontend", "full stack", "testing", "automation", "system design"],
        "database engineering": ["sql", "database", "postgres", "mysql", "warehouse", "data modeling"],
        "cloud & devops": ["docker", "kubernetes", "aws", "azure", "gcp", "devops", "ci", "cd", "cloud"],
    }

    @staticmethod
    def _normalize_text(value):
        if not value:
            return ""
        normalized = value.lower()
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
    def _extract_username(github_url):
        if not github_url:
            return None

        target = github_url.full_url if hasattr(github_url, "full_url") else str(github_url)
        parsed = urlparse(target)
        if parsed.netloc.lower().removeprefix("www.") != "github.com":
            return None
        path = parsed.path.strip("/")

        if path:
            username = path.split("/")[0]
            if re.fullmatch(r"[A-Za-z0-9-]+", username) and username.lower() != "login":
                return username

        return None

    @staticmethod
    def _extract_repo_name(github_url):
        if not github_url:
            return None

        target = github_url.full_url if hasattr(github_url, "full_url") else str(github_url)
        parsed = urlparse(target)
        if parsed.netloc.lower().removeprefix("www.") != "github.com":
            return None
        parts = [p for p in parsed.path.strip("/").split("/") if p]
        if len(parts) >= 2:
            repo_name = parts[1]
            if re.fullmatch(r"[A-Za-z0-9_.-]+", repo_name) and repo_name.lower() not in {"tab", "repositories", "projects", "stars", "followers", "following"}:
                return repo_name

        return None

    @staticmethod
    def extract_url_from_text(text):
        if not text:
            return None

        raw_text = str(text)

        match = re.search(r"https?://github\.com/[A-Za-z0-9-]+(?:/[A-Za-z0-9_.-]+)?", raw_text, re.IGNORECASE)
        if match:
            return match.group(0)

        match = re.search(r"(?:https?://)?(?:www\.)?github\.com/([A-Za-z0-9-]+)", raw_text, re.IGNORECASE)
        if match:
            return f"https://github.com/{match.group(1)}"

        match = re.search(r"\bgithub\s*[:\-]?\s*([A-Za-z0-9-]+)|\bgit\s*[:\-]\s*([A-Za-z0-9-]+)", raw_text, re.IGNORECASE)
        if match:
            username = match.group(1) or match.group(2)
            if username and username.lower() not in {"com", "login", "al", "repo", "repository", "profile"}:
                return f"https://github.com/{username}"

        return None

    @staticmethod
    def _fetch_json(url):
        if not url:
            return {}

        target = url.full_url if hasattr(url, "full_url") else str(url)
        headers = {
            "User-Agent": "Talent-Acquisition/1.0",
            "Accept": "application/vnd.github+json",
        }
        token = os.environ.get("GITHUB_TOKEN")
        if token:
            headers["Authorization"] = f"Bearer {token}"

        request = Request(target, headers=headers)

        try:
            with urlopen(request, timeout=15) as response:
                payload = response.read().decode("utf-8")
        except HTTPError as e:
            if e.code in (403, 404):
                return {"_http_status": e.code, "message": "Not Found / Inaccessible"}
            return {}
        except Exception:
            return {}

        try:
            return json.loads(payload)
        except json.JSONDecodeError:
            return {}

    @classmethod
    def _extract_repo_skills(cls, repo):
        skills = set()
        language = cls._normalize_text(repo.get("language", ""))
        if language:
            skills.add(language)

        topics = repo.get("topics", []) or []
        for topic in topics:
            normalized_topic = cls._normalize_text(topic)
            if normalized_topic:
                skills.add(normalized_topic)

        text_parts = [repo.get("name", ""), repo.get("description", ""), language, " ".join(topics)]
        combined = " ".join(part for part in text_parts if part)
        skills.update(cls._skill_matches(combined))
        return skills

    @classmethod
    def _extract_abilities(cls, skills):
        abilities = []
        normalized_skills = " ".join(skills).lower()

        for ability, keywords in cls.ABILITY_KEYWORDS.items():
            if any(keyword in normalized_skills.split() or keyword in normalized_skills for keyword in keywords):
                abilities.append(ability)

        if not abilities and skills:
            abilities.append("software engineering")

        return abilities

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
    def _empty_result(github_url=None):
        return {
            "username": None,
            "profile_url": github_url,
            "bio": "",
            "skills": [],
            "abilities": [],
            "repositories": [],
            "evidence": [],
            "has_private_repos": False,
            "private_repos": [],
            "notice": "",
            "job_compatibility": {
                "score": 0.0,
                "matched_skills": [],
                "missing_skills": [],
            },
        }

    @classmethod
    def extract(cls, github_url, job_description=None):
        username = cls._extract_username(github_url)
        specific_repo = cls._extract_repo_name(github_url)

        if not username:
            return cls._empty_result(github_url)

        profile = cls._fetch_json(f"https://api.github.com/users/{username}")
        repos = cls._fetch_json(f"https://api.github.com/users/{username}/repos")
        if not isinstance(profile, dict):
            profile = {}

        repo_entries = []
        skill_set = set()
        evidence = []
        private_repos = []

        bio = profile.get("bio") or ""
        bio_skills = cls._skill_matches(bio)
        skill_set.update(bio_skills)
        evidence.extend({"skill": skill, "source": "profile_bio", "confidence": 0.45} for skill in bio_skills)

        # Failsafe: if a specific repository URL was linked/requested, check if private/restricted
        if specific_repo:
            specific_repo_data = cls._fetch_json(f"https://api.github.com/repos/{username}/{specific_repo}")
            is_specific_private = (
                isinstance(specific_repo_data, dict)
                and (
                    specific_repo_data.get("private") is True
                    or specific_repo_data.get("visibility") == "private"
                    or specific_repo_data.get("_http_status") in (403, 404)
                    or specific_repo_data.get("message") in ("Not Found", "Not Found / Inaccessible")
                )
            )
            # If not in public repos or returned 404/403/private, report as private repository
            if is_specific_private or (isinstance(repos, list) and not any(isinstance(r, dict) and r.get("name") == specific_repo for r in repos)):
                private_repos.append(specific_repo)
                repo_entries.append({
                    "name": specific_repo,
                    "description": "Private repository (authentication required to view code)",
                    "language": "Private",
                    "topics": [],
                    "url": f"https://github.com/{username}/{specific_repo}",
                    "is_private": True,
                    "visibility": "private",
                    "status": "Private Repository",
                })

        if isinstance(repos, list):
            for repo in repos[:10]:
                if not isinstance(repo, dict):
                    continue
                if repo.get("fork") or repo.get("archived"):
                    continue

                repo_name = repo.get("name", "")
                if any(r.get("name") == repo_name for r in repo_entries):
                    continue

                is_private = bool(repo.get("private") or repo.get("visibility") == "private")
                if is_private:
                    private_repos.append(repo_name)

                description = repo.get("description") or ("Private repository" if is_private else "")
                language = repo.get("language") or ("Private" if is_private else "")
                topics = repo.get("topics", []) or []
                repo_url = repo.get("html_url") or f"https://github.com/{username}/{repo_name}"
                languages_url = repo.get("languages_url") or ""

                repo_entry = {
                    "name": repo_name,
                    "description": description,
                    "language": language,
                    "topics": topics,
                    "url": repo_url,
                    "is_private": is_private,
                    "visibility": "private" if is_private else "public",
                    "status": "Private Repository" if is_private else "Public",
                }

                repo_tokens = cls._extract_repo_skills(repo)
                skill_set.update(repo_tokens)
                repo_confidence = 0.75 if repo.get("description") or repo.get("topics") else 0.55
                evidence.extend(
                    {"skill": skill, "source": "repository", "repository": repo_name, "confidence": repo_confidence}
                    for skill in repo_tokens
                )

                if languages_url and not is_private:
                    languages_payload = cls._fetch_json(languages_url)
                    if isinstance(languages_payload, dict):
                        repo_entry["languages"] = sorted(languages_payload.keys())
                        for lang_name in languages_payload:
                            skill_set.add(cls._normalize_text(lang_name))
                            evidence.append({
                                "skill": cls._normalize_text(lang_name),
                                "source": "repository_languages",
                                "repository": repo_name,
                                "confidence": 0.85,
                            })

                repo_entries.append(repo_entry)

        normalized_skills = sorted({skill for skill in skill_set if skill})
        abilities = cls._extract_abilities(normalized_skills)
        compatibility = cls._compute_job_compatibility(normalized_skills, job_description)

        has_private = len(private_repos) > 0 or profile.get("total_private_repos", 0) > 0
        notice = ""
        if private_repos:
            notice = f"🔒 {len(private_repos)} private repository(s) detected: {', '.join(private_repos)}. Source code is private."
        elif profile.get("public_repos") == 0:
            notice = "Candidate profile has 0 public repositories. Repositories may be private or restricted."

        return {
            "username": username,
            "profile_url": profile.get("html_url") or github_url,
            "bio": profile.get("bio") or "",
            "skills": normalized_skills,
            "abilities": abilities,
            "repositories": repo_entries,
            "evidence": evidence,
            "has_private_repos": has_private,
            "private_repos": private_repos,
            "notice": notice,
            "job_compatibility": compatibility,
        }
