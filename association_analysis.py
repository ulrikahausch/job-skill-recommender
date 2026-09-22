import pandas as pd

from mlxtend.frequent_patterns import apriori, association_rules
from paths import PROJECT_ROOT


DATA_PATH = PROJECT_ROOT / "data" / "cleaned_jobs.csv"
RULES_PATH = PROJECT_ROOT / "data" / "association_rules.csv"

MIN_SUPPORT = 0.01
MIN_CONFIDENCE = 0.30
MIN_LIFT = 1.5


def load_data():
    return pd.read_csv(DATA_PATH)


def prepare_transactions(df):
    df["skills_list"] = df["job_skills"].str.split(",").apply(
        lambda x: list(set(skill.strip() for skill in x if skill.strip()))
    )

    transactions = (
        df[["job_link", "skills_list"]]
        .explode("skills_list")
        .assign(value=True)
        .pivot_table(
            index="job_link",
            columns="skills_list",
            values="value",
            fill_value=False,
            aggfunc="max"
        )
        .astype(bool)
    )

    # Skills below 1% support cannot produce frequent itemsets anyway
    transactions = transactions.loc[
        :, transactions.mean() >= MIN_SUPPORT
    ]

    print(f"Jobs: {transactions.shape[0]:,}")
    print(f"Skills: {transactions.shape[1]:,}")

    return transactions


def find_itemsets(transactions, min_support=MIN_SUPPORT):
    itemsets = apriori(
        transactions,
        min_support=min_support,
        use_colnames=True,
        low_memory=True
    )

    itemsets["length"] = itemsets["itemsets"].apply(len)

    print(f"Frequent itemsets: {len(itemsets):,}")

    return itemsets


def find_rules(itemsets):
    rules = association_rules(
        itemsets,
        metric="confidence",
        min_threshold=MIN_CONFIDENCE
    )

    rules = rules[
        (rules["lift"] >= MIN_LIFT) &
        (rules["antecedents"].apply(len) <= 3) &
        (rules["consequents"].apply(len) == 1)
    ].copy()

    return rules.sort_values(
        ["lift", "confidence"],
        ascending=False
    )


def recommend_skills(user_skills, rules, n=10):
    user_skills = set(skill.lower().strip() for skill in user_skills)

    matches = rules[
        rules["antecedents"].apply(
            lambda x: set(x).issubset(user_skills)
        )
    ].copy()

    matches["skill"] = matches["consequents"].apply(
        lambda x: next(iter(x))
    )

    matches = matches[
        ~matches["skill"].isin(user_skills)
    ]

    return (
        matches
        .sort_values(["confidence", "lift"], ascending=False)
        .drop_duplicates("skill")
        .head(n)[["skill", "support", "confidence", "lift"]]
    )


def test_support(transactions):
    print("\nSupport sensitivity:")

    for support in [0.005, 0.01, 0.02, 0.03, 0.05]:
        itemsets = apriori(
            transactions,
            min_support=support,
            use_colnames=True,
            low_memory=True
        )

        print(
            f"support={support:.3f}: "
            f"{len(itemsets):,} itemsets"
        )


def save_rules(rules):
    output = rules.copy()

    output["antecedents"] = output["antecedents"].apply(
        lambda x: ", ".join(sorted(x))
    )
    output["consequents"] = output["consequents"].apply(
        lambda x: ", ".join(sorted(x))
    )

    output.to_csv(RULES_PATH, index=False)


def main():
    df = load_data()
    transactions = prepare_transactions(df)

    test_support(transactions)

    itemsets = find_itemsets(transactions)
    rules = find_rules(itemsets)

    print(f"Association rules: {len(rules):,}")

    # Example
    user_skills = ["python", "machine learning", "pytorch"]
    print("\nRecommended skills:")
    print(recommend_skills(user_skills, rules).to_string(index=False))

    save_rules(rules)


if __name__ == "__main__":
    main()
