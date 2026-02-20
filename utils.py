from IPython.display import HTML, display
import logging
import coloredlogs
import os
import torch
import torch.nn as nn
import torch.nn.functional as F


class dotdict(dict):
    """
    A dictionary subclass that allows accessing dictionary keys as attributes.

    This can make code more readable by allowing `obj.key` instead of `obj['key']`.

    Examples
    --------
    >>> d = dotdict({'a': 1, 'b': 2})
    >>> d.a
    1
    >>> d.b
    2
    """

    def __getattr__(self, name):
        """
        Allows accessing dictionary values using dot notation (e.g., `obj.key`).

        Parameters
        ----------
        name : str
            The name of the attribute (which corresponds to a dictionary key).

        Returns
        -------
        Any
            The value associated with the given key.

        Raises
        ------
        AttributeError
            If the `name` (key) does not exist in the dictionary.
        """
        return self[name]

def set_pbar_style(bar_fill_color: str = '#007ACC', text_color: str = '#FFFFFF'):
    """
    Injects CSS into the Jupyter notebook to style ipywidgets and tqdm progress bars,
    with vertical centering, monospaced font, and improved aesthetics for dark backgrounds.
    """
    display(HTML(f"""
    <style>
        .cell-output-ipywidget-background {{
            background-color: transparent !important;
        }}

        .progress {{
            background-color: transparent !important;
            display: flex !important;
            align-items: center !important;
            height: 20px !important;
            position: relative !important;
            border-radius: 20px !important;
            width: 100% !important;
        }}

        .progress-bar {{
            background-color: {bar_fill_color} !important;
            height: 10px !important;
            width: 0%;
            position: absolute !important;
            top: 50% !important;
            transform: translateY(-50%) !important;
            border-radius: 20px !important;
            transition: width 0.3s ease !important;
        }}

        .widget-label,
        .widget-readout,
        .widget-html-content {{
            color: {text_color} !important;
            font-family: Consolas, monospace !important;
        }}
    </style>
    """))


class LoggerSetup:
    """
    A class to set up a logger with console (colored) and file logging.
    Logs are appended to a specified file within a 'logs/' directory.
    """
    def __init__(self, log_name: str, log_level: str = 'INFO', filename: str = 'app.log'):
        """
        Initializes the logger.

        Parameters
        ----------
        log_name : str, optional
            The name of the logger. Defaults to the name of the current module.
        log_level : str, optional
            The logging level (e.g., 'DEBUG', 'INFO', 'WARNING', 'ERROR', 'CRITICAL').
            Defaults to 'INFO'.
        filename : str, optional
            The base name of the log file (e.g., 'app.log').
            The file will be saved in a 'logs/' directory: 'logs/app.log'.
            Logs will be appended to this file across runs.
        """
        self.log = logging.getLogger(log_name)
        numeric_level = getattr(logging, log_level.upper(), None)
        if not isinstance(numeric_level, int):
            raise ValueError(f'Invalid log level: {log_level}')

        self.log.setLevel(numeric_level)

        if not self.log.handlers:
            coloredlogs.install(level=numeric_level, logger=self.log)

            log_dir = 'logs'
            if not os.path.exists(log_dir):
                os.makedirs(log_dir)

            log_file_path = os.path.join(log_dir, filename)

            if os.path.exists(log_file_path):
                # If the log file already exists, append a newline to separate logs
                with open(log_file_path, 'a') as f:
                    f.write('\n')

            file_handler = logging.FileHandler(log_file_path, mode='a')
            file_handler.setLevel(numeric_level)

            file_formatter = logging.Formatter('%(asctime)s %(name)s %(levelname)s %(message)s')
            file_handler.setFormatter(file_formatter)

            self.log.addHandler(file_handler)

    def get_logger(self) -> logging.Logger:
        """
        Returns the configured logger instance.
        """
        return self.log

def trainable_params(module: torch.nn.Module) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad)

def report_component_params(model):
    print("Trainable parameter breakdown")
    print("-" * 40)

    # HilbertScan
    hs = trainable_params(model.hilbert_scan)
    print(f"HilbertScan:        {hs}")

    # Input projection
    ip = trainable_params(model.uproject)
    print(f"Input projection:   {ip}")

    # S4D layers
    s41 = trainable_params(model.s4_1)
    s42 = trainable_params(model.s4_2)
    print(f"S4D layer 1:        {s41}")
    print(f"S4D layer 2:        {s42}")

    # Classifier head
    fc = trainable_params(model.fc)
    print(f"Classification head:{fc}")

    total = trainable_params(model)
    print("-" * 40)
    print(f"TOTAL:             {total}")
#call with model = GalaxyClassifierS4D(num_classes=NUM_CLASSES, colored=COLORED).to(DEVICE)
#report_component_params(model)

    
