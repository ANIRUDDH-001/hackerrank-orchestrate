from __future__ import annotations

from dataclasses import dataclass, field

from agent.classifier import ClassificationResult


@dataclass(frozen=True)
class IntentProfile:
    canonical_intent: str = "general_support"
    search_query: str = ""
    product_area_hint: str = ""
    must_include_terms: tuple[str, ...] = ()
    response_terms: tuple[str, ...] = ()
    avoid_areas: tuple[str, ...] = ()
    force_escalate_if_no_exact_evidence: bool = False

    @property
    def has_constraints(self) -> bool:
        return bool(
            self.must_include_terms
            or self.response_terms
            or self.avoid_areas
            or self.force_escalate_if_no_exact_evidence
        )


DEFAULT_PROFILE = IntentProfile()


def normalize_ticket_intent(
    classification: ClassificationResult,
    *,
    issue: str,
    subject: str,
) -> IntentProfile:
    """Apply deterministic query/area normalization for known brittle intents."""
    text = f"{subject} {issue}".lower()
    domain = classification.domain

    profile = _match_profile(domain, text)
    if profile is DEFAULT_PROFILE:
        return profile

    classification.search_query = profile.search_query
    classification.product_area_hint = profile.product_area_hint
    return profile


def _match_profile(domain: str, text: str) -> IntentProfile:
    if domain == "hackerrank":
        if _has_any(text, "payment", "order id", "money", "refund", "charged", "billing"):
            return IntentProfile(
                canonical_intent="hackerrank_billing_payment_refund",
                search_query="hackerrank subscription payment billing refund",
                product_area_hint="billing",
                must_include_terms=("billing", "payment", "refund", "subscription", "charge"),
                response_terms=("billing", "payment", "refund", "subscription", "charge", "support"),
                avoid_areas=("greenhouse", "applicant-tracking-systems", "test health", "release-notes"),
                force_escalate_if_no_exact_evidence=True,
            )

        if _has_all(text, "apply", "tab") or _has_any(text, "job application", "apply tab"):
            return IntentProfile(
                canonical_intent="hackerrank_apply_tab_job_application",
                search_query="hackerrank apply tab job application candidate",
                product_area_hint="job-search-and-applications",
                must_include_terms=("apply", "application", "job"),
                response_terms=("apply", "application", "job", "candidate"),
                avoid_areas=("integrations/scheduling", "google calendar"),
                force_escalate_if_no_exact_evidence=True,
            )

        if _has_any(text, "compatible check", "compatibility", "zoom connectivity", "system check"):
            return IntentProfile(
                canonical_intent="hackerrank_compatibility_zoom_check",
                search_query="hackerrank compatibility check zoom connectivity assessment",
                product_area_hint="test setup compatibility interview",
                must_include_terms=("compatibility", "zoom", "connectivity", "system check"),
                response_terms=("compatibility", "zoom", "connectivity", "system", "browser"),
                avoid_areas=("practice-coding-challenges", "submissions", "badges"),
                force_escalate_if_no_exact_evidence=True,
            )

        if _has_any(text, "rescheduling", "reschedule", "scheduled time") and _has_any(
            text, "assessment", "test"
        ):
            return IntentProfile(
                canonical_intent="hackerrank_assessment_reschedule",
                search_query="hackerrank reschedule assessment candidate reinvite test",
                product_area_hint="screen/managing-tests",
                must_include_terms=("reschedule", "reinvite", "invite", "assessment", "test"),
                response_terms=("reschedule", "reinvite", "invite", "assessment", "test", "recruiter"),
                avoid_areas=("greenhouse", "applicant-tracking-systems", "public link"),
                force_escalate_if_no_exact_evidence=True,
            )

        if _has_any(text, "inactivity", "inactive", "timeout", "hr lobby", "screen share"):
            return IntentProfile(
                canonical_intent="hackerrank_candidate_interviewer_inactivity_timeout",
                search_query="hackerrank candidate inactivity timeout interview screen share lobby",
                product_area_hint="interview",
                must_include_terms=("inactivity", "inactive", "timeout"),
                response_terms=("inactive", "inactivity", "timeout"),
                avoid_areas=("release-notes",),
                force_escalate_if_no_exact_evidence=True,
            )

        if _has_any(text, "remove interviewer", "remove an interviewer", "remove user", "remove employee", "remove them"):
            return IntentProfile(
                canonical_intent="hackerrank_remove_user_interviewer",
                search_query="hackerrank remove user interviewer team member account",
                product_area_hint="settings/teams-management",
                must_include_terms=("remove", "delete", "deactivate", "team", "user", "member"),
                response_terms=("remove", "delete", "deactivate", "team", "user", "member"),
                avoid_areas=("community/additional-resources", "account-settings", "login"),
                force_escalate_if_no_exact_evidence=True,
            )

    if domain == "claude":
        if _has_any(text, "improve the models", "improve models", "data retention", "how long") and _has_any(
            text, "data", "privacy", "models"
        ):
            return IntentProfile(
                canonical_intent="claude_model_improvement_data_retention",
                search_query="claude data retention improve models privacy",
                product_area_hint="privacy-and-legal",
                must_include_terms=("retention", "improve", "model", "privacy", "data"),
                response_terms=("retention", "improve", "model", "privacy", "data"),
                avoid_areas=("outputs", "terms", "anomaly detection", "features-and-capabilities"),
                force_escalate_if_no_exact_evidence=True,
            )

        if _has_any(text, "bedrock", "aws"):
            return IntentProfile(
                canonical_intent="claude_amazon_bedrock_requests_failing",
                search_query="claude amazon bedrock customer support contact failing requests",
                product_area_hint="amazon-bedrock",
                must_include_terms=("bedrock", "aws", "amazon", "support", "contact"),
                response_terms=("bedrock", "aws", "amazon", "support", "contact"),
                avoid_areas=("team-and-enterprise-plans", "projects", "enterprise search"),
                force_escalate_if_no_exact_evidence=True,
            )

        if _has_any(text, "lti", "students", "professor", "college"):
            return IntentProfile(
                canonical_intent="claude_lti_students_education",
                search_query="claude lti students education setup",
                product_area_hint="education",
                must_include_terms=("lti", "student", "education", "college", "classroom", "campus"),
                response_terms=("lti", "student", "education", "college", "classroom", "campus"),
                avoid_areas=("visual", "chart", "sports", "features-and-capabilities"),
                force_escalate_if_no_exact_evidence=True,
            )

    return DEFAULT_PROFILE


def _has_any(text: str, *needles: str) -> bool:
    return any(needle in text for needle in needles)


def _has_all(text: str, *needles: str) -> bool:
    return all(needle in text for needle in needles)
