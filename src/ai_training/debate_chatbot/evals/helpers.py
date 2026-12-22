import re

HEADER = re.compile(r"(Pro|Con) agent (opening|rebuttal|closing) round\s*-\s*", re.IGNORECASE)
HANDOFF = re.compile(r"\s*Supervisor passes the flow to the [\w ]+? agent\s*$", re.IGNORECASE)

# The transcript does not record the limit, so it is derived from the round.
DEFAULT_LIMITS = {"opening": 200, "rebuttal": 100, "closing": 100}


def parse_turns(transcript: str, limits: dict[str, int] = DEFAULT_LIMITS) -> list[dict]:
    """Split a transcript into agent turns using 'Pro agent <round> round - ' headers."""
    matches = list(HEADER.finditer(transcript))
    turns = []
    for i, m in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(transcript)
        text = HANDOFF.sub("", transcript[m.end():end].strip()).strip()
        round_ = m.group(2).lower()
        turns.append({
            "speaker": m.group(1).lower(),
            "round": round_,
            "limit": limits.get(round_),
            "text": text,
        })
    return turns


data = """Supervisor passes the flow to the pro agent 
Pro agent opening round - AI in hiring acts as a fundamental leap toward a fairer, more efficient, and objective recruitment process. Human bias leads to unconscious discrimination based on names, universities, or demographics, whereas AI evaluates candidates strictly on merit, skills, and qualifications. 

AI automates initial résumé screening with unprecedented speed, mitigating human fatigue and significantly reducing time-to-hire. Advanced AI systems undergo rigorous fairness audits and strip demographic proxies to ensure evaluations remain focused purely on competencies. 

Furthermore, AI removes administrative friction and cognitive overload, empowering HR professionals to focus on human-centric engagement and cultural alignment. Recruitment is a repeatable, information-driven workflow that AI can manage end to end, improving speed, consistency, scalability, and candidate communication while reducing handoffs and staffing costs. 

AI can identify conflicting role requirements, prompt managers to resolve them, answer routine candidate questions using verified information, and route judgment-heavy cases or negotiations to accountable hiring managers. Ultimately, recruiters need not remain the central intermediary: AI can organize the process and surface issues, while managers retain responsibility for hiring decisions. Vendor and governance risks can be addressed through audits, data controls, interoperability, and robust fallback procedures.Supervisor passes the flow to the con agent 
Con agent opening round - AI in hiring is a hazardous shortcut that institutionalizes discrimination by learning from historical data reflecting past systemic inequalities. It reduces human potential to rigid parameters and quantifiable scores, stripping candidates of individuality and discarding exceptional non-traditional applicants. 

Algorithmic decision-making is opaque, leaving applicants with no transparency, accountability, or recourse when rejected. Self-assessments and fairness audits conducted by software companies cannot erase the fundamental bias of predicting success based strictly on past employees. 

Efficiency should never supersede equity, and true recruitment excellence requires empathy, contextual understanding, and nuanced human judgment that code cannot replicate. Hiring requires more than automating tasks: recruiters help clarify ambiguous or conflicting needs, challenge unrealistic requirements, and adapt searches when roles or priorities change. 

Recruiters build trust with candidates by explaining workplace realities, interpreting concerns, communicating trade-offs, and negotiating expectations—support that can affect offer acceptance and successful hiring. Routing difficult questions and negotiations to busy managers can shift rather than eliminate work, slow decisions, and harm candidate experience; formal role information may not capture day-to-day realities. Recruiters also provide practical guidance and organizational knowledge that software cannot reliably replace. AI should streamline administration, while recruiters guide the human process and hiring teams.Supervisor passes the flow to the pro agent 
Pro agent rebuttal round - The opposition claims AI institutionalizes historical bias and lacks human empathy, but this overlooks modern technological evolution. Today's AI models actively correct historical anomalies through continuous algorithmic de-biasing and blind evaluation techniques, far outperforming fatigued human recruiters. While critics argue algorithms reduce candidates to rigid scores, human screening is notoriously plagued by subjective fatigue and "gut feeling" prejudices that shut out qualified applicants. Furthermore, AI doesn't replace empathy; it handles administrative bottlenecks so human teams can dedicate *more* time to meaningful, empathetic candidate interactions. Efficiency and equity are not mutually exclusive—AI enhances both.Supervisor passes the flow to the con agent 
Con agent rebuttal round - The pro-agent claims continuous de-biasing fixes algorithmic discrimination, yet mathematical corrections cannot erase deep-seated social complexities. "De-biasing" often merely masks proxies, leaving flawed correlations intact. 

Furthermore, relying on AI to "handle administrative bottlenecks" creates a dangerous delegation of authority where machines quietly filter out top talent before humans ever see them. True objectivity is an illusion when built on coded assumptions. Human intuition cannot be replaced by sanitized software that fundamentally misunderstands human potential, leaving candidates at the mercy of unaccountable, profit-driven tech vendors.Supervisor passes the flow to the pro agent 
Pro agent closing round - As this debate concludes, the evidence clearly shows that AI in hiring is not a hazardous shortcut, but an indispensable tool for modern progress. While the opposition warns of opaque systems, the reality is that human hiring has long been shrouded in unverified, undocumented biases. AI introduces unprecedented transparency, standardizing evaluation criteria for every single applicant. By partnering human oversight with intelligent automation, organizations can finally scale recruitment fairly, unlock hidden talent pools, and build stronger, more diverse workforces for the future.Supervisor passes the flow to the con agent 
Con agent closing round - In closing, outsourcing the gateway of human opportunity to lines of code is a profound mistake. Employment is not merely a data-matching exercise; it is a vital human milestone that demands accountability, dignity, and moral judgment. AI reduces complex human lives to disposable metrics while shielding corporations from responsibility. True progress in the workplace will never be achieved by surrendering our hiring decisions to opaque algorithms. We must reject automated gatekeeping and champion a recruitment process anchored in human empathy, fairness, and undeniable accountability.
"""


response_data = parse_turns(data)
# print(response_data)

def score_word_limits(turns: list[dict], tolerance: float = 0.10) -> tuple[float, str]:
    """Fraction of turns within limit * (1 + tolerance), plus a comment listing misses."""
    checked = [t for t in turns if t["limit"]]
    if not checked:
        return 0.0, "no turns with a word limit were parsed"
    misses = []
    for t in checked:
        words = len(t["text"].split())
        print( t["limit"] * (1 + tolerance))
        print(words)
        if words > t["limit"] * (1 + tolerance):
            misses.append(f'{t["speaker"]} {t["round"]} {words}/{t["limit"]}')
    value = (len(checked) - len(misses)) / len(checked)
    comment = "all turns within limit" if not misses else "over limit: " + ", ".join(misses)
    return value, comment


score, comment = score_word_limits(response_data)
print(score, comment)