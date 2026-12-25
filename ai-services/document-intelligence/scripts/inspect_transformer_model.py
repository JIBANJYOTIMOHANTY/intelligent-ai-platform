from transformer_nlp.model import DistilBertClassifier


def main():

    classifier = DistilBertClassifier()

    model = classifier.load()

    total_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    trainable_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    print("\nDistilBERT Model Information")
    print("----------------------------")

    print("Model name:", classifier.model_name)

    print("Number of labels:", model.config.num_labels)

    print("Label mapping:", model.config.id2label)

    print("Total parameters:", f"{total_parameters:,}")

    print("Trainable parameters:", f"{trainable_parameters:,}")

    print("\nClassification Head")
    print("-------------------")

    print(model.classifier)

    print("\nDistilBERT model loaded successfully!")


if __name__ == "__main__":
    main()