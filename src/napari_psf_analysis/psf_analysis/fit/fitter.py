from typing import Tuple

import numpy as np
from numpy._typing import ArrayLike

from napari_psf_analysis.psf_analysis.fit.estimator import (
    YXEstimator,
    ZEstimator,
    ZYXEstimator,
)
from napari_psf_analysis.psf_analysis.fit.fit_1d import evaluate_1d_gaussian
from napari_psf_analysis.psf_analysis.fit.fit_2d import evaluate_2d_gaussian
from napari_psf_analysis.psf_analysis.fit.fit_3d import (
    cholesky_to_covariance,
    evaluate_3d_gaussian_cholesky,
)
from napari_psf_analysis.psf_analysis.image import (
    Calibrated1DImage,
    Calibrated2DImage,
    Calibrated3DImage,
)
from napari_psf_analysis.psf_analysis.records import (
    YXFitRecord,
    ZFitRecord,
    ZYXFitRecord,
)
from napari_psf_analysis.psf_analysis.sample import YXSample, ZSample, ZYXSample
from napari_psf_analysis.psf_analysis.utils import fwhm


class ZFitter:
    """
    Fit a 1D Gaussian to the Z pixel column centered in the YX plane.
    """

    image: Calibrated3DImage
    _estimator: ZEstimator

    def __init__(self, image: Calibrated3DImage):
        self.image = image
        self._estimator = ZEstimator(image=self.image, z_sample=self._get_z_sample())

    def _get_z_sample(self) -> ZSample:
        shape = self.image.data.shape

        return ZSample(
            image=Calibrated1DImage(
                data=self.image.data[:, shape[1] // 2, shape[2] // 2],
                spacing=(self.image.spacing[0],),
            )
        )

    def _fit_gaussian(self) -> Tuple[ArrayLike, ArrayLike]:
        from scipy.optimize import curve_fit

        return curve_fit(
            evaluate_1d_gaussian,
            xdata=self._estimator.sample.get_ravelled_coordinates(),
            ydata=self._estimator.sample.image.data,
            p0=[
                self._estimator.get_background(),
                self._estimator.get_amplitude(),
                self._estimator.get_centroid(),
                self._estimator.get_sigma(),
            ],
        )

    def fit(self) -> ZFitRecord:
        """
        Fit 1D Gaussian to Z pixel column centered in YX plane.

        Returns
        -------
        Fitted parameters and standard error
        """
        optimal_parameters, covariance = self._fit_gaussian()
        error = np.abs(np.sqrt(np.diag(covariance)))

        return ZFitRecord(
            z_bg=optimal_parameters[0],
            z_amp=optimal_parameters[1],
            z_mu=optimal_parameters[2],
            z_sigma=np.abs(optimal_parameters[3]),
            z_fwhm=fwhm(np.abs(optimal_parameters[3])),
            z_bg_sde=error[0],
            z_amp_sde=error[1],
            z_mu_sde=error[2],
            z_sigma_sde=error[3],
        )


class YXFitter:
    image: Calibrated3DImage
    _estimator: YXEstimator

    def __init__(self, image: Calibrated3DImage):
        self.image = image
        self._estimator = YXEstimator(image=self.image, yx_sample=self._get_yx_sample())

    def _get_yx_sample(self) -> YXSample:
        shape = self.image.data.shape

        return YXSample(
            image=Calibrated2DImage(
                data=self.image.data[shape[0] // 2], spacing=self.image.spacing[1:]
            )
        )

    def _fit_gaussian(self) -> Tuple[ArrayLike, ArrayLike]:
        from scipy.optimize import curve_fit

        return curve_fit(
            evaluate_2d_gaussian,
            xdata=self._estimator.sample.get_ravelled_coordinates(),
            ydata=self._estimator.sample.image.data.ravel(),
            p0=[
                self._estimator.get_background(),
                self._estimator.get_amplitude(),
                *self._estimator.get_centroid(),
                self._estimator.get_sigmas()[0] ** 2,
                0,
                self._estimator.get_sigmas()[1] ** 2,
            ],
        )

    def _get_principal_components(
        self, optimal_params: ArrayLike
    ) -> Tuple[float, float]:
        yx_cov_matrix = np.array(
            [
                [optimal_params[4], optimal_params[5]],
                [optimal_params[5], optimal_params[6]],
            ]
        )
        pc = np.sort(np.abs(np.sqrt(np.linalg.eigvals(yx_cov_matrix))))[::-1]
        return tuple(pc)

    def fit(self) -> YXFitRecord:
        optimal_parameters, covariance = self._fit_gaussian()
        principal_components = self._get_principal_components(optimal_parameters)
        error = np.abs(np.sqrt(np.diag(covariance)))

        return YXFitRecord(
            yx_bg=optimal_parameters[0],
            yx_amp=optimal_parameters[1],
            y_mu=optimal_parameters[2],
            x_mu=optimal_parameters[3],
            yx_cyy=optimal_parameters[4],
            yx_cyx=optimal_parameters[5],
            yx_cxx=optimal_parameters[6],
            y_fwhm=fwhm(np.abs(np.sqrt(optimal_parameters[4]))),
            x_fwhm=fwhm(np.abs(np.sqrt(optimal_parameters[6]))),
            yx_pc1_fwhm=fwhm(principal_components[0]),
            yx_pc2_fwhm=fwhm(principal_components[1]),
            yx_bg_sde=error[0],
            yx_amp_sde=error[1],
            y_mu_sde=error[2],
            x_mu_sde=error[3],
            yx_cyy_sde=error[4],
            yx_cyx_sde=error[5],
            yx_cxx_sde=error[6],
        )


class ZYXFitter:
    image: Calibrated3DImage
    _estimator: ZYXEstimator

    def __init__(self, image: Calibrated3DImage):
        self.image = image
        self._estimator = ZYXEstimator(
            image=self.image,
            zyx_sample=ZYXSample(
                image=self.image,
            ),
        )

    def _fit_gaussian(self) -> Tuple[ArrayLike, ArrayLike]:
        from scipy.optimize import curve_fit

        minimum_sigma = min(self.image.spacing) * 1e-3
        maximum_sigma = (
            max(
                max(
                    (size - 1) * spacing
                    for size, spacing in zip(self.image.data.shape, self.image.spacing)
                ),
                min(self.image.spacing),
            )
            * 10
        )
        initial_sigmas = np.maximum(self._estimator.get_sigmas(), minimum_sigma)

        return curve_fit(
            evaluate_3d_gaussian_cholesky,
            xdata=self._estimator.sample.get_ravelled_coordinates(),
            ydata=self._estimator.sample.image.data.ravel(),
            p0=[
                self._estimator.get_background(),
                self._estimator.get_amplitude(),
                *self._estimator.get_centroid(),
                np.log(initial_sigmas[0]),
                0,
                np.log(initial_sigmas[1]),
                0,
                0,
                np.log(initial_sigmas[2]),
            ],
            bounds=(
                [-np.inf] * 5
                + [
                    np.log(minimum_sigma),
                    -maximum_sigma,
                    np.log(minimum_sigma),
                    -maximum_sigma,
                    -maximum_sigma,
                    np.log(minimum_sigma),
                ],
                [np.inf] * 5
                + [
                    np.log(maximum_sigma),
                    maximum_sigma,
                    np.log(maximum_sigma),
                    maximum_sigma,
                    maximum_sigma,
                    np.log(maximum_sigma),
                ],
            ),
            x_scale="jac",
        )

    def fit(self) -> ZYXFitRecord:
        optimal_parameters, covariance = self._fit_gaussian()

        covariance_matrix = cholesky_to_covariance(*optimal_parameters[5:])
        covariance_entries = (
            covariance_matrix[0, 0],
            covariance_matrix[0, 1],
            covariance_matrix[0, 2],
            covariance_matrix[1, 1],
            covariance_matrix[1, 2],
            covariance_matrix[2, 2],
        )
        principal_components = self._get_principal_components(covariance_matrix)

        log_lzz, lyz, log_lyy, lzx, lyx, log_lxx = optimal_parameters[5:]
        lzz, lyy, lxx = np.exp([log_lzz, log_lyy, log_lxx])
        covariance_jacobian = np.array(
            [
                [2 * lzz**2, 0, 0, 0, 0, 0],
                [lyz * lzz, lzz, 0, 0, 0, 0],
                [lzx * lzz, 0, 0, lzz, 0, 0],
                [0, 2 * lyz, 2 * lyy**2, 0, 0, 0],
                [0, lzx, lyx * lyy, lyz, lyy, 0],
                [0, 0, 0, 2 * lzx, 2 * lyx, 2 * lxx**2],
            ]
        )
        covariance_entry_errors = np.sqrt(
            np.diag(covariance_jacobian @ covariance[5:, 5:] @ covariance_jacobian.T)
        )
        error = np.concatenate(
            (
                np.sqrt(np.diag(covariance)[:5]),
                covariance_entry_errors,
            )
        )

        return ZYXFitRecord(
            zyx_bg=optimal_parameters[0],
            zyx_amp=optimal_parameters[1],
            zyx_z_mu=optimal_parameters[2],
            zyx_y_mu=optimal_parameters[3],
            zyx_x_mu=optimal_parameters[4],
            zyx_czz=covariance_entries[0],
            zyx_czy=covariance_entries[1],
            zyx_czx=covariance_entries[2],
            zyx_cyy=covariance_entries[3],
            zyx_cyx=covariance_entries[4],
            zyx_cxx=covariance_entries[5],
            zyx_z_fwhm=fwhm(np.sqrt(covariance_matrix[0, 0])),
            zyx_y_fwhm=fwhm(np.sqrt(covariance_matrix[1, 1])),
            zyx_x_fwhm=fwhm(np.sqrt(covariance_matrix[2, 2])),
            zyx_pc1_fwhm=fwhm(principal_components[0]),
            zyx_pc2_fwhm=fwhm(principal_components[1]),
            zyx_pc3_fwhm=fwhm(principal_components[2]),
            zyx_bg_sde=error[0],
            zyx_amp_sde=error[1],
            zyx_z_mu_sde=error[2],
            zyx_y_mu_sde=error[3],
            zyx_x_mu_sde=error[4],
            zyx_czz_sde=error[5],
            zyx_czy_sde=error[6],
            zyx_czx_sde=error[7],
            zyx_cyy_sde=error[8],
            zyx_cyx_sde=error[9],
            zyx_cxx_sde=error[10],
        )

    def _get_principal_components(
        self, covariance_matrix: ArrayLike
    ) -> Tuple[float, float, float]:
        pc = np.sqrt(np.linalg.eigvalsh(covariance_matrix)[::-1])
        return tuple(pc)
