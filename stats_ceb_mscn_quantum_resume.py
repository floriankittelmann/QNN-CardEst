import argparse
from datetime import datetime
from qnn_cardest_data.StatsQueryEncDataset import StatsQueryEncDataset
from qnn_cardest_models.QuantumMSCN import QuantumMSCN
from qnn_cardest_models.SupervisedLearningPyTorch import SupervisedLearningPyTorch, resume_training
from qnn_cardest_utils.eval_helper import count_parameters_in_model

from qnn_cardest_utils.simulator_helper import get_cpu_sampler

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Start Training on Quantum Computer",
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--reps-layers", type=int, help="REQUIRED repetitions layers", required=True)
    parser.add_argument("--reps-qnn", type=int, help="REQUIRED repetitions qnn", required=True)
    parser.add_argument("--batch-size", type=int, default=64, help="REQUIRED batch-size", required=True)
    parser.add_argument("--multiple-rot-blocks", action=argparse.BooleanOptionalAction)
    parser.add_argument("--resume-folder-name", type=str, required=True)
    parser.add_argument("--wandb-run-id", type=str, required=True)
    args = parser.parse_args()
    config = vars(args)

    reps_layers = int(config['reps_layers'])
    reps_qnn = int(config['reps_qnn'])
    batch_size = int(config['batch_size'])
    multiple_rot_blocks = bool(config['multiple_rot_blocks'])
    resume_folder_name = str(config['resume_folder_name'])
    wandb_run_id = str(config['wandb_run_id'])

    encoding_mode = StatsQueryEncDataset.MODE_COMBINATION_NUMERIC_ENCODED

    sampler = get_cpu_sampler()

    qnn_rotation_block = "rx"
    caption_r = "rx"
    if multiple_rot_blocks:
        qnn_rotation_block = ["rx", "ry", "rz"]
        caption_r = "rxryrz"
    model = QuantumMSCN(reps_layers=reps_layers, reps_qnn=reps_qnn, _sampler=sampler,
                        qnn_rotation_block=qnn_rotation_block)
    dataset = StatsQueryEncDataset(encoding_mode=encoding_mode)

    nof_epochs = 500
    resume_training(
        model=model,
        dataset=dataset,
        nof_max_epochs=nof_epochs,
        batch_size=batch_size,
        wandb_run_id=wandb_run_id,
        folder_name_in_results=resume_folder_name,
        log_results_filesystem_resume=True
    )
