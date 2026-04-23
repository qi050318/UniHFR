from .data_builder_cross import DataBuilder_cross


def dataset_entry(this_task_info):
    return globals()[this_task_info.task_name]