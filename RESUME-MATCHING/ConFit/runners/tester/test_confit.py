from transformers import HfArgumentParser, set_seed
from dataclasses import dataclass, field, asdict
from src.model.confit import (
    ConFitModel,
    ConFitModelArguments
)
from src.utils.test_embedding_networks import (
    EmbeddingNetworkTestArguments,
    load_test_data,
    get_metric_and_representations,
    evaluate,
    evaluate_speed
)
import torch
import os
import json
import sys


os.environ["TOKENIZERS_PARALLELISM"] = "true"


@dataclass
class ModelArguments:
    model_checkpoint_name: str = field(
        default="epoch=3-step=5532.ckpt",
        metadata={"help": "Name of the model checkpoint file"},
    )

def load_model(test_args: EmbeddingNetworkTestArguments, model_args: ModelArguments):
    model_args_file = os.path.join(test_args.model_path, "model_args.json")
    with open(model_args_file, "r", encoding="utf-8") as fread:
        model_args_dict = json.load(fread)

    loaded_model_args = ConFitModelArguments(**model_args_dict)

    model = ConFitModel(loaded_model_args)

    checkpoint_path = os.path.join(
        test_args.model_path, model_args.model_checkpoint_name
    )
    model.load_state_dict(torch.load(checkpoint_path)["state_dict"])
    return model, loaded_model_args


def main(test_args: EmbeddingNetworkTestArguments, model_args: ModelArguments):
    set_seed(test_args.seed)
    all_test_data = load_test_data(test_args)
    model, loaded_model_args = load_model(test_args, model_args)

    ## evaluate performance
    (
        metric,
        test_rid_to_representation,
        test_jid_to_representation,
    ) = get_metric_and_representations(model, loaded_model_args, test_args, all_test_data)
    
    eval_results = evaluate(
        metric=metric,
        test_rid_to_representation=test_rid_to_representation,
        test_jid_to_representation=test_jid_to_representation,
        test_args=test_args,
    )

    ## evaluate speed
    eval_speed = evaluate_speed(model, loaded_model_args, test_args, all_test_data)

    return


if __name__ == "__main__":
    parser = HfArgumentParser(
        dataclass_types=(EmbeddingNetworkTestArguments, ModelArguments),
        description="resume matching testing",
    )
    if len(sys.argv) == 2 and sys.argv[1].endswith(".json"):
        # If we pass only one argument to the script and it's the path to a json file,
        # let's parse it to get our arguments.
        test_args, model_args = parser.parse_json_file(
            json_file=os.path.abspath(sys.argv[1])
        )
    else:
        test_args, model_args = parser.parse_args_into_dataclasses()
    print("received test_args:")
    print(json.dumps(asdict(test_args), indent=2, sort_keys=True))
    print("received model_args:")
    print(json.dumps(asdict(model_args), indent=2, sort_keys=True))
    main(test_args, model_args)
