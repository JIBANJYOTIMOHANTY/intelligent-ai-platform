
from pprint import pprint

from transformer_nlp.predictor import DistilBertPredictor


def main():

    predictor = DistilBertPredictor()
    predictor.load()

    print("\n" + "=" * 60)
    print("SINGLE ARTICLE PREDICTION")
    print("=" * 60)

    article = """
    Manchester United secured an important victory after scoring
    two goals in the second half of the football match.
    The manager praised the players for their excellent performance.
    """

    result = predictor.predict(article)

    pprint(result)

    print("\n" + "=" * 60)
    print("BATCH ARTICLE PREDICTION")
    print("=" * 60)

    articles = [
        """
        The stock market experienced a significant rise as
        technology companies reported strong quarterly profits.
        """,

        """
        The government announced new policies to improve
        education and healthcare across the country.
        """,

        """
        The football team won the championship after an
        impressive performance in the final match.
        """,

        """
        Researchers have developed a new artificial intelligence
        system capable of understanding human language.
        """,

        """
        The latest movie received positive reviews from
        critics and audiences following its release.
        """
    ]

    results = predictor.predict_batch(articles)

    for index, prediction in enumerate(results, start=1):

        print(f"\nArticle {index}")

        print(
            "Predicted category:",
            prediction["predicted_category"]
        )

        print(
            "Confidence:",
            f'{prediction["confidence"]:.4f}'
        )

        print("All probabilities:")

        pprint(prediction["probabilities"])


if __name__ == "__main__":
    main()
