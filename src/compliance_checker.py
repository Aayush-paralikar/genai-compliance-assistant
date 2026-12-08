"""Configurable internal-control compliance checklist and grounded RAG assessment."""

from __future__ import annotations

from typing import Callable, List, Optional, Protocol, Sequence, Type, TypeVar

from pydantic import BaseModel

from src.config import AppConfig, load_config
from src.document_retriever import DocumentRetriever
from src.prompt_templates import COMPLIANCE_SYSTEM_INSTRUCTION, build_compliance_prompt
from src.response_validator import validate_compliance_response
from src.schemas import (
    ComplianceAssessmentLLM,
    ComplianceAssessmentResult,
    ComplianceFinding,
    ComplianceStatus,
    ControlCriterion,
    ProcessedDocument,
)

SchemaT = TypeVar("SchemaT", bound=BaseModel)


class StructuredLLMClient(Protocol):
    """Protocol for structured Gemini client or test stub."""

    model_name: str

    def generate_structured(
        self,
        prompt: str,
        system_instruction: str,
        response_schema: Type[SchemaT],
    ) -> SchemaT:
        ...


DEFAULT_CONTROL_CHECKLIST: List[ControlCriterion] = [
    ControlCriterion(
        criterion_id="CTL-01",
        category="Access Control",
        title="Least Privilege & Periodic Access Reviews",
        description=(
            "Does the policy define role-based access control, least-privilege authorization, "
            "formal access approval, and periodic user access reviews?"
        ),
        keywords=["access control", "least privilege", "role-based", "access review", "authorization", "privileges"],
    ),
    ControlCriterion(
        criterion_id="CTL-02",
        category="Password Management",
        title="Password Complexity, Length & Lifecycle",
        description=(
            "Does the policy specify concrete password standards such as minimum length, complexity, "
            "lockout thresholds, rotation or expiration rules, and prohibited password reuse?"
        ),
        keywords=["password", "passphrase", "complexity", "length", "lockout", "expiration", "credentials"],
    ),
    ControlCriterion(
        criterion_id="CTL-03",
        category="Multi-Factor Authentication",
        title="MFA Scope & Enforcement",
        description=(
            "Does the policy mandate multi-factor authentication (MFA) for remote access, "
            "privileged accounts, cloud services, and standard enterprise logins?"
        ),
        keywords=["multi-factor", "mfa", "two-factor", "2fa", "authentication", "privileged access", "remote"],
    ),
    ControlCriterion(
        criterion_id="CTL-04",
        category="User Onboarding and Offboarding",
        title="Joiner-Mover-Leaver Provisioning & Revocation",
        description=(
            "Does the policy define formal onboarding provisioning and timely offboarding access "
            "revocation SLAs upon employee or contractor termination?"
        ),
        keywords=["onboarding", "offboarding", "termination", "joiner", "revocation", "provisioning", "hr"],
    ),
    ControlCriterion(
        criterion_id="CTL-05",
        category="Data Classification",
        title="Information Classification Tiers & Handling",
        description=(
            "Does the policy define explicit data classification levels (e.g., Public, Internal, "
            "Confidential, Restricted) and handling rules for each tier?"
        ),
        keywords=["data classification", "confidential", "restricted", "internal", "public", "labeling", "handling"],
    ),
    ControlCriterion(
        criterion_id="CTL-06",
        category="Data Encryption",
        title="Encryption at Rest & in Transit",
        description=(
            "Does the policy require strong cryptographic standards (e.g., AES-256, TLS 1.2/1.3) "
            "and key management controls for sensitive data at rest and in transit?"
        ),
        keywords=["encryption", "aes", "tls", "cryptographic", "at rest", "in transit", "key management"],
    ),
    ControlCriterion(
        criterion_id="CTL-07",
        category="Data Retention and Deletion",
        title="Retention Schedules & Secure Disposal",
        description=(
            "Does the policy establish specific retention periods by record type and procedures for "
            "secure deletion, destruction, or sanitization when retention expires?"
        ),
        keywords=["data retention", "retention period", "deletion", "disposal", "destruction", "archival"],
    ),
    ControlCriterion(
        criterion_id="CTL-08",
        category="Backup and Recovery",
        title="Backup Frequency, Testing & Continuity",
        description=(
            "Does the policy specify backup frequency, offsite/immutable storage, restoration testing, "
            "and Recovery Time / Recovery Point Objectives (RTO/RPO)?"
        ),
        keywords=["backup", "recovery", "restoration", "rto", "rpo", "disaster recovery", "continuity"],
    ),
    ControlCriterion(
        criterion_id="CTL-09",
        category="Incident Reporting and Response",
        title="Security Incident Detection, Escalation & Timelines",
        description=(
            "Does the policy define what constitutes a security incident, reporting channels, "
            "mandatory reporting timeframes, triage steps, and post-incident review?"
        ),
        keywords=["incident", "breach", "reporting", "escalation", "timeframe", "containment", "response"],
    ),
    ControlCriterion(
        criterion_id="CTL-10",
        category="Logging and Monitoring",
        title="Audit Logging, Alerting & Log Retention",
        description=(
            "Does the policy specify security event logging requirements, SIEM monitoring, "
            "log integrity protection, and audit log retention duration?"
        ),
        keywords=["logging", "monitoring", "audit log", "siem", "alerts", "telemetry", "tamper"],
    ),
    ControlCriterion(
        criterion_id="CTL-11",
        category="Third-Party/Vendor Management",
        title="Vendor Risk Assessment & Contractual Controls",
        description=(
            "Does the policy require pre-onboarding vendor security due diligence, contractual data "
            "protection terms, and periodic third-party risk reassessments?"
        ),
        keywords=["vendor", "third-party", "supplier", "due diligence", "assessment", "contract", "dpa"],
    ),
    ControlCriterion(
        criterion_id="CTL-12",
        category="Change Management",
        title="Authorized Production & Configuration Changes",
        description=(
            "Does the policy define change request documentation, peer review, testing, rollback "
            "plans, and approval gates before modifying production systems?"
        ),
        keywords=["change management", "change request", "approval", "testing", "rollback", "deployment"],
    ),
    ControlCriterion(
        criterion_id="CTL-13",
        category="Employee Security Awareness",
        title="Security & Privacy Training Cadence",
        description=(
            "Does the policy require mandatory security awareness and data privacy training at "
            "onboarding and annually thereafter, including phishing readiness?"
        ),
        keywords=["awareness", "training", "annual", "phishing", "education", "acknowledgment"],
    ),
    ControlCriterion(
        criterion_id="CTL-14",
        category="Privacy and Data Handling",
        title="Personal Data Minimization, Consent & Rights",
        description=(
            "Does the policy address personal data collection limits, purpose limitation, "
            "cross-border transfers, data subject rights, and privacy impact reviews?"
        ),
        keywords=["privacy", "personal data", "pii", "data subject", "minimization", "consent", "gdpr"],
    ),
]


def get_default_checklist() -> List[ControlCriterion]:
    """Return a fresh copy of the 14 generic internal-control review criteria."""
    return [criterion.model_copy(deep=True) for criterion in DEFAULT_CONTROL_CHECKLIST]


def build_criterion_query(criterion: ControlCriterion) -> str:
    """Combine domain-specific criterion title, category, and keywords for TF-IDF search."""
    keyword_text = " ".join(criterion.keywords)
    if keyword_text:
        return f"{criterion.category} {criterion.title} {keyword_text}".strip()
    return f"{criterion.category} {criterion.title} {criterion.description}".strip()


def assess_single_criterion(
    criterion: ControlCriterion,
    retriever: DocumentRetriever,
    llm_client: StructuredLLMClient,
    config: Optional[AppConfig] = None,
    top_k: Optional[int] = None,
) -> ComplianceFinding:
    """Retrieve evidence for a single control criterion and assess policy coverage."""
    cfg = config or load_config()
    query = build_criterion_query(criterion)
    retrieved_chunks = retriever.retrieve(
        query=query,
        top_k=top_k if top_k is not None else cfg.top_k_chunks,
        min_similarity=cfg.min_similarity_threshold,
        config=cfg,
    )

    if not retrieved_chunks:
        return ComplianceFinding(
            criterion_id=criterion.criterion_id,
            category=criterion.category,
            criterion_title=criterion.title,
            review_criterion=criterion.description,
            status=ComplianceStatus.NOT_FOUND,
            evidence_summary=(
                "No relevant policy excerpts cleared the retrieval similarity threshold for this criterion."
            ),
            supporting_excerpts=[],
            validated_references=[],
            cited_pages=[],
            potential_gap=(
                f"No explicit evidence addressing '{criterion.category}' was retrieved from the uploaded document. "
                "Note: Absence in this PDF does not prove the control is absent in operational practice or in another standalone policy."
            ),
            recommended_action=(
                f"Verify with policy owners whether '{criterion.category}' is governed by a separate standard/procedure "
                "or whether explicit requirements should be incorporated into this policy."
            ),
            limitations=(
                "Automated TF-IDF retrieval found no matching terms above the similarity threshold; "
                "verify manually in case different terminology was used."
            ),
            retrieved_chunks=[],
        )

    prompt = build_compliance_prompt(criterion=criterion, retrieved_chunks=retrieved_chunks)
    raw_finding = llm_client.generate_structured(
        prompt=prompt,
        system_instruction=COMPLIANCE_SYSTEM_INSTRUCTION,
        response_schema=ComplianceAssessmentLLM,
    )
    return validate_compliance_response(
        raw_json_or_model=raw_finding,
        criterion=criterion,
        retrieved_chunks=retrieved_chunks,
    )


def run_compliance_assessment(
    document: ProcessedDocument,
    criteria: Sequence[ControlCriterion],
    retriever: DocumentRetriever,
    llm_client: StructuredLLMClient,
    config: Optional[AppConfig] = None,
    progress_callback: Optional[Callable[[int, int, ControlCriterion], None]] = None,
) -> ComplianceAssessmentResult:
    """Assess all configured control checklist criteria against the indexed document."""
    cfg = config or load_config()
    findings: List[ComplianceFinding] = []
    total = len(criteria)

    for idx, criterion in enumerate(criteria):
        if progress_callback is not None:
            progress_callback(idx, total, criterion)
        finding = assess_single_criterion(
            criterion=criterion,
            retriever=retriever,
            llm_client=llm_client,
            config=cfg,
        )
        findings.append(finding)

    found_count = sum(1 for f in findings if f.status == ComplianceStatus.FOUND)
    partial_count = sum(1 for f in findings if f.status == ComplianceStatus.PARTIALLY_ADDRESSED)
    not_found_count = sum(1 for f in findings if f.status == ComplianceStatus.NOT_FOUND)
    unclear_count = sum(1 for f in findings if f.status == ComplianceStatus.UNCLEAR)

    return ComplianceAssessmentResult(
        document_id=document.document_id,
        document_name=document.filename,
        model_used=getattr(llm_client, "model_name", ""),
        total_criteria=len(findings),
        found_count=found_count,
        partially_addressed_count=partial_count,
        not_found_count=not_found_count,
        unclear_count=unclear_count,
        findings=findings,
    )
