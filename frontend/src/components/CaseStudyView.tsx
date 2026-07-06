import styles from './StaticPage.module.css';

/** Static content, rendered verbatim per the project brief. */
export function CaseStudyView() {
  return (
    <div className={styles.page}>
      <h1 className={styles.title}>Case Study: Explainable Fraud Detector</h1>
      <p className={styles.lead}>
        The core challenge of this project wasn't selecting the highest-performing fraud model. It was designing an
        operational workflow around the model's error profile.
      </p>

      <p className={styles.paragraph}>
        <strong>The model decision</strong> I evaluated several model variants and found that XGBoost with SMOTE
        achieved the best F1 score (0.75). However, I deployed XGBoost with class weights instead because it
        delivered 0.93 recall. In fraud and compliance settings, the cost of missing fraudulent transactions is
        typically higher than the cost of investigating additional false positives.
      </p>

      <p className={styles.paragraph}>
        This created a deliberate tradeoff: improved fraud capture at the expense of significantly lower precision
        (0.34).
      </p>

      <p className={styles.paragraph}>
        <strong>The tradeoff that followed</strong> That decision defined the rest of the system design. At 0.34
        precision, most transactions flagged as fraud are actually legitimate. Without additional structure,
        analysts would spend most of their time reviewing noise rather than actionable cases.
      </p>

      <p className={styles.paragraph}>
        As a result, the system needed to do more than predict fraud. It needed to generate usable, auditable
        context for every decision at scale. This requirement motivated both the retrieval and agent layers.
      </p>

      <p className={styles.paragraph}>
        <strong>Grounded retrieval</strong> To support explainability, I built a retrieval system grounded in model
        evidence rather than generic prompting.
      </p>

      <p className={styles.paragraph}>
        The transaction's top SHAP features are converted into a query against a fraud-policy knowledge base. The
        retrieved policy context is then used to generate a plain-English explanation of why the transaction was
        flagged. This ensures that explanations are directly tied to the same signals used by the model.
      </p>

      <p className={styles.paragraph}>
        <strong>The agent layer</strong> On top of this, I built an agent that evaluates each flagged transaction in
        context. It reviews the merchant's historical activity, retrieves relevant policy guidance, and recommends
        whether the case should be escalated for human review or cleared.
      </p>

      <p className={styles.paragraph}>
        Each recommendation is logged with supporting evidence, including retrieved policy references and model
        signals, creating an auditable decision trail.
      </p>

      <p className={styles.paragraph}>
        <strong>What the agent surfaced, unplanned</strong> During a fairness review, I identified a potential
        correlation between model outcomes and city population. I documented the finding and added a governance
        note recommending periodic review if the effect became more pronounced over time.
      </p>

      <p className={styles.paragraph}>
        During a later test, the agent retrieved and cited this governance note as part of its recommendation
        process, demonstrating that previously recorded decisions could influence future outputs in a consistent
        and traceable way.
      </p>

      <p className={styles.paragraph}>
        <strong>Data quality fixes</strong> Along the way, I addressed two data quality issues:
      </p>
      <ul className={styles.list}>
        <li>
          Merchant names contained a legacy "fraud_" prefix artifact, which I removed during preprocessing.
        </li>
        <li>
          I replaced a distance feature based on raw coordinate differences with a proper geographic distance
          calculation, removing reliance on user-provided or implicit location approximations.
        </li>
      </ul>

      <p className={styles.paragraph}>
        <strong>What this demonstrates</strong> The final system is not a fraud classifier with explainability,
        retrieval, and agents layered on top. It is an operational workflow built around a deliberate business
        decision: prioritize fraud detection, accept a higher volume of false positives, and equip reviewers with
        structured evidence to handle those cases efficiently, consistently, and transparently.
      </p>
    </div>
  );
}
