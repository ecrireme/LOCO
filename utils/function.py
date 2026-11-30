import os
import subprocess
import sys
from typing import Any, List, Tuple, Union

import requests
import wandb
from tqdm.auto import tqdm

# hex color table
COLOR_TABLE = {
    "red": "#FF0000",
    "green": "#00FF00",
    "blue": "#0000FF",
    "yellow": "#FFFF00",
    "cyan": "#00FFFF",
    "magenta": "#FF00FF",
    "white": "#FFFFFF",
    "black": "#000000",
    "gray": "#808080",
    "grey": "#808080",
    "pink": "#FFC0CB",
    "orange": "#FFA500",
    "brown": "#A52A2A",
    "gold": "#FFD700",
    "silver": "#C0C0C0",
    "purple": "#800080",
    "violet": "#EE82EE",
    "indigo": "#4B0082",
    "maroon": "#800000",
    "olive": "#808000",
    "navy": "#000080",
    "teal": "#008080",
    "lime": "#00FF00",
    "aqua": "#00FFFF",
    "fuchsia": "#FF00FF",
    "aliceblue": "#F0F8FF",
    "antiquewhite": "#FAEBD7",
    "aquamarine": "#7FFFD4",
    "azure": "#F0FFFF",
    "beige": "#F5F5DC",
    "bisque": "#FFE4C4",
    "blanchedalmond": "#FFEBCD",
    "blueviolet": "#8A2BE2",
    "burlywood": "#DEB887",
    "cadetblue": "#5F9EA0",
    "chartreuse": "#7FFF00",
    "chocolate": "#D2691E",
    "coral": "#FF7F50",
    "cornflowerblue": "#6495ED",
    "cornsilk": "#FFF8DC",
    "crimson": "#DC143C",
    "darkblue": "#00008B",
    "darkcyan": "#008B8B",
    "darkgoldenrod": "#B8860B",
    "darkgray": "#A9A9A9",
    "darkgreen": "#006400",
    "darkkhaki": "#BDB76B",
    "darkmagenta": "#8B008B",
    "darkolivegreen": "#556B2F",
    "darkorange": "#FF8C00",
    "darkorchid": "#9932CC",
    "darkred": "#8B0000",
    "darksalmon": "#E9967A",
    "darkseagreen": "#8FBC8F",
    "darkslateblue": "#483D8B",
    "darkslategray": "#2F4F4F",
    "darkturquoise": "#00CED1",
    "darkviolet": "#9400D3",
    "deeppink": "#FF1493",
    "skyblue": "#87CEEB",
    "vscode": "#6777c5",
}


def import_class(class_path) -> Any:
    """ """
    class_module, class_name = class_path.rsplit(".", 1)
    module = __import__(class_module, fromlist=[class_name])
    _class = getattr(module, class_name)
    return _class


def tqdm_safe(iterator: Any, force_pbar=False, **tqdm_kwargs) -> Union[Any, tqdm]:
    if wandb.run is not None or force_pbar:
        if "colour" in tqdm_kwargs:
            tqdm_kwargs["colour"] = COLOR_TABLE.get(tqdm_kwargs["colour"]) or tqdm_kwargs["colour"]
        return tqdm(
            iterator,
            file=sys.stdout,
            dynamic_ncols=True,
            **tqdm_kwargs,
        )
    else:
        return iterator


def wandb_safe(*args, **kwargs):
    if wandb.run is not None:
        wandb.run.log(*args, **kwargs)
    else:
        pass


def download_url(url: str, path: str, num_try: int = 5) -> None:
    """Download model checkpoint from a given URL."""
    done = False
    while not done:
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)

            # stream the download
            with requests.get(url, stream=True) as response:
                response.raise_for_status()

                total_size = int(response.headers.get("content-length", 0))  # bytes
                block_size = 1024  # 1 KiB chunks
                progress_bar = tqdm_safe(
                    range(total_size),
                    force_pbar=True,
                    unit="B",
                    unit_scale=True,
                    desc=f"Downloading {url} to {path}",
                    colour="cyan",
                )

                with open(path, "wb") as file:
                    for chunk in response.iter_content(chunk_size=block_size):
                        if chunk:
                            file.write(chunk)
                            progress_bar.update(len(chunk))

                progress_bar.close()

            print(f"\n✅ Checkpoint downloaded to {path}")
            done = True

        except Exception as e:
            print(f"\n❌ Error downloading checkpoint: {e}")
            if os.path.exists(path):
                os.remove(path)  # drop the partial file
            num_try -= 1
            if num_try == 0:
                raise
            print(f"🔄 Retrying... {num_try} attempts left")


def get_gpu_id(logical_index: int = 0) -> str:
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=pci.bus_id", "--format=csv,noheader,nounits"],
        stdout=subprocess.PIPE,
    )
    return result.stdout.decode("utf-8").strip().split("\n")[logical_index]


def symlink_data(input_dir, output_dir, cond=lambda x: True, overwrite=False):
    for data in os.listdir(input_dir):
        if cond(data):
            if os.path.exists(os.path.join(output_dir, data)):
                if overwrite:
                    os.remove(os.path.join(output_dir, data))
                # else:
                #     print(f"File {data} already exists in {output_dir}. Skipping symlink.")
                #     continue
            os.symlink(
                os.path.abspath(os.path.join(input_dir, data)),
                os.path.abspath(os.path.join(output_dir, data)),
                target_is_directory=os.path.isdir(os.path.join(input_dir, data)),
            )


def group_contiguous_slices(indices: List[int]) -> Tuple[List[slice], List[slice]]:
    if not indices:
        return [], []

    indices = sorted(indices)
    data_slices = []
    idx_slices = []

    start = indices[0]
    end = start + 1
    idx_start = 0

    for i in range(1, len(indices)):
        if indices[i] == indices[i - 1] + 1:
            end += 1
        else:
            data_slices.append(slice(start, end))
            idx_slices.append(slice(idx_start, i))

            start = indices[i]
            end = start + 1
            idx_start = i

    data_slices.append(slice(start, end))
    idx_slices.append(slice(idx_start, len(indices)))

    return data_slices, idx_slices
