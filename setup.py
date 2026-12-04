from setuptools import find_packages, setup

# Read the contents of requirements file
with open("requirements.txt") as f:
    requirements = f.read().splitlines()

crazyflie_packages = ["mocap_client", "natnet_receiver", "switching_cbf_qp", "utils"]

setup(
    name="union_cbf_base",
    version="0.1",
    packages=find_packages() + crazyflie_packages + ["natnet_receiver.vendor"],
    package_dir={
        package: f"crazyflie_impl/{package}" for package in crazyflie_packages
    },
    package_data={"natnet_receiver.vendor": ["LICENSE"]},
    install_requires=requirements,
    extras_require={"crazyflie": ["cfclient~=2026.8.1"]},
    entry_points={
        "console_scripts": [
            "crazyflie_simulate=switching_cbf_qp.single_integrator_simulation:cli",
        ],
    },
)
