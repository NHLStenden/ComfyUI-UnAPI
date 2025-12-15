
# ComfyUI-unAPI

A Python tool to convert ComfyUI API workflows to UI workflows.

## Features

- Convert API workflows into UI workflow with automatic layout estimation.
- Easily configurable screen size and margins.

## Installation

Clone this repository and install the required dependencies:

```bash
git clone https://github.com/NHLStenden/ComfyUI-unAPI.git
cd ComfyUI-unAPI
pip install -r requirements.txt
```

## Usage

### Basic Conversion

```bash
python main.py --api workflow_API.json --out restored_workflow.json
```

## Contributing

1. Fork the repository.
2. Create a new branch (`git checkout -b feature-branch`).
3. Make your changes.
4. Commit your changes (`git commit -am 'Add feature'`).
5. Push to the branch (`git push origin feature-branch`).
6. Create a new Pull Request.

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

# Acknowledgements
NHL Stenden: For providing the foundational code and utilities.
Martin Bosgra: Author and primary maintainer of the project.
