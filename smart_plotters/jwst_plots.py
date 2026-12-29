import matplotlib.pyplot as plt
import numpy as np
import astropy.units as u 
from astropy.coordinates import SkyCoord
from astropy.wcs import WCS
from astropy.visualization import simple_norm
from astropy.nddata import Cutout2D
from astropy.io import fits
from astropy.table import Table
#from cmd_plot import Plotter
from smart_plotters.cmd_plot import Plotter
import regions
from regions import Regions
from astroquery.svo_fps import SvoFps
from dust_extinction.averages import CT06_MWGC, CT06_MWLoc

class JWSTCatalog(Plotter):
    def __init__(self, catalog):
        super().__init__()
        self.catalog = catalog

        try: 
            self.coords = self.catalog['skycoord_ref']
            self.ra = self.coords.ra
            self.dec = self.coords.dec
        except KeyError:
            self.coords = SkyCoord(ra=self.catalog['ra']*u.deg, dec=self.catalog['dec']*u.deg)
            self.ra = self.catalog['ra']
            self.dec = self.catalog['dec']
        self.filters = self.get_band_names()

    def band(self, band):
        try: 
            return self.catalog[f'mag_vega_{band.lower()}']
        except KeyError:
            try:
                return self.catalog[f'mag_ab_{band.lower()}']
            except KeyError:
                raise KeyError(f"Band {band} not found in catalog. Available bands: {self.get_band_names()}")

    def emag(self, band):
        try: 
            return self.catalog[f'emag_vega_{band.lower()}']
        except KeyError:
            try:
                return self.catalog[f'emag_ab_{band.lower()}']
            except KeyError:
                raise KeyError(f"Band {band} not found in catalog. Available bands: {self.get_band_names()}")

    def get_band_names(self):
        return [colname[-5:] for colname in self.catalog.colnames if colname.startswith('qfit_')]

    def color(self, band1, band2):
        band1_mag = self.band(band1)
        band2_mag = self.band(band2)
        return np.subtract(band1_mag, band2_mag)

    def flux(self, band):
        return self.catalog[f'flux_jy_{band.lower()}']

    def eflux(self, band):
        return self.catalog[f'eflux_jy_{band.lower()}']

    def plot_position(self, ax=None, **kwargs):
        if ax is None:
            ax = plt.gca()
        ax.scatter(self.ra, self.dec, **kwargs)
        #ax.set_xlabel('Declination')
        #ax.set_ylabel('Right Ascension')
        return ax

    def plot_band_histogram(self, band, min=None, max=None, num=50, ax=None, **kwargs):
        if ax is None:
            ax = plt.gca()
        if min is None:
            min = np.min(self.band(band))
        if max is None:
            max = np.max(self.band(band))
        h, bins = np.histogram(self.band(band), range=(min, max), bins=num)
        ax.step(bins[:-1], h, where='mid', **kwargs)
        #ax.hist(self.band(band), **kwargs)
        ax.set_xlabel(f'{band.upper()} Magnitude')
        ax.set_ylabel('Star Count')
        return ax

    def get_Av_182410(self, ext=CT06_MWGC()):
        av182410 = (self.color('f182m', 'f410m')) / (ext(1.82*u.um) - ext(4.10*u.um))
        return av182410

    def get_Av_212410(self, ext=CT06_MWGC()):
        av212410 = (self.color('f212n', 'f410m')) / (ext(2.12*u.um) - ext(4.10*u.um))
        return av212410
    
    def get_Av(self, band1, band2, ext=CT06_MWGC()):
        return (self.color(band1, band2)) / (ext(int(band1[1:-1])/100*u.um) - ext(int(band2[1:-1])/100*u.um))

    def get_avg_Av(self, ext=CT06_MWGC()):
        return avg_Av(self, ext=ext)

    def plot_extinction_vector(band1, band2, band3, band4, ax=None, ext=CT06_MWLoc(), scale=200, start=(0,0), color='k', head_width=0.1, **kwargs):
        if ax is None:
            ax = plt.gca()
        w1 = int(band1[1:-1])/100*u.um
        w2 = int(band2[1:-1])/100*u.um
        w3 = int(band3[1:-1])/100*u.um
        w4 = int(band4[1:-1])/100*u.um
        e_1 = ext(w1) * scale
        e_2 = ext(w2) * scale
        e_3 = ext(w3) * scale
        e_4 = ext(w4) * scale
        #ax.arrow(start[0], start[1], e_1-e_2, e_3-e_4, color=color, head_width=head_width, label=f'$A_V={scale}$', **kwargs)
        ax.annotate("", xytext=start, xy=(start[0] + e_1 - e_2, start[1] + e_3 - e_4),
                    arrowprops=dict(arrowstyle="->", color=color, lw=2, **kwargs),
                    label=f'$A_V={scale}$')

    def get_qf_mask(self, qf=0.4):
        bands = self.get_band_names()
        mask = np.logical_and.reduce([np.logical_or(np.array(self.catalog[f'qfit_{band}']) < qf, np.isnan(np.array(self.catalog[f'mag_ab_{band}']))) for band in bands])

        return mask
    
    def table_qf_mask(self):
        mask = self.get_qf_mask()
        return self.catalog[mask]

    def get_brights_mask(self):
        mask_187 = np.logical_and(self.band('f187n') < 15, self.color('F187N', 'F182M') < -0.3)
        mask = np.logical_or(~mask_187, np.isnan(np.array(self.band('f187n'))))
        mask_405 = np.logical_and(self.band('f405n') < 13.5, self.color('F405N', 'F410M') < -0.3)
        mask &= np.logical_or(~mask_405, np.isnan(np.array(self.band('f405n'))))
        return mask

    def get_count_mask(self, err=0.05):
        mask = np.array([self.catalog[colname] < err for colname in self.catalog.colnames if colname.startswith('emag')])
        mask = mask.max(axis=0)
        return mask

    def get_region_mask(self, reg, wcs):
        mask = np.zeros(len(self.catalog), dtype=bool)
        for r in reg:
            mask += r.contains(self.coords, wcs=wcs)
        return mask

    def table_region_mask(self, reg, wcs):
        mask = self.get_region_mask(reg, wcs)
        return self.catalog[mask]

    def apply_mask(self, mask):
        return self.catalog[mask]

    def get_multi_detection_mask(self):
        # Mask for detection in more than one filter
        combine_mask = np.zeros(len(self.catalog), dtype=int)
        for band in self.get_band_names():
            combine_mask += ~np.isnan(self.catalog[f'mag_ab_{band}'])

        return combine_mask > 1

    def get_all_filters_mask(self):
        # Mask for detection in all filters
        combine_mask = np.zeros(len(self.catalog), dtype=int)
        for band in self.get_band_names():
            combine_mask += ~np.isnan(self.band(band))

        return combine_mask == len(self.get_band_names())


def make_cat_use(basepath = '/orange/adamginsburg/jwst/cloudc/', merr=0.05, qf=0.4):
    # Open catalog file
    #cat_fn = f'{basepath}/catalogs/basic_merged_indivexp_photometry_tables_merged.fits'
    #cat_fn = f'{basepath}/catalogs/iterative_merged_indivexp_photometry_tables_merged.fits'
    cat_fn = f'{basepath}/catalogs/basic_merged_indivexp_photometry_tables_merged_12182025.fits'
    basetable = Table.read(cat_fn)

    # Create JWSTCatalog object
    base_jwstcatalog = JWSTCatalog(basetable)

    # Mask for quality factor
    mask_qf = base_jwstcatalog.get_qf_mask(qf)

    # Mask for count
    mask_count = base_jwstcatalog.get_count_mask(err=merr)

    # Mask for bad bright stars
    mask_brights = base_jwstcatalog.get_brights_mask()

    # Mask for detections in more than one band
    mask_multi = base_jwstcatalog.get_multi_detection_mask()

    # Combine Masks
    mask = np.logical_and(mask_qf, mask_count)
    mask = np.logical_and(mask, mask_brights)
    mask = np.logical_and(mask, mask_multi)

    # Return catalog with quality factor mask
    cat_use = JWSTCatalog(basetable[mask])
    return cat_use

def make_cat_sat(basepath='/orange/adamginsburg/jwst/cloudc/'):
    # Open catalog file
    cat_fn = f'{basepath}/catalogs/basic_merged_indivexp_photometry_tables_merged_resbgsub_m7_qualcuts_oksep2221.fits'
    # f'{basepath}/catalogs/iterative_merged_indivexp_photometry_tables_merged.fits'
    # cat_fn = f'{basepath}/catalogs/iterative_merged_indivexp_photometry_tables_merged_iter3_qualcuts_oksep2221.fits'
    basetable = Table.read(cat_fn)

    base_jwstcatalog = JWSTCatalog(basetable)

    mask_qf = base_jwstcatalog.get_qf_mask(0.4)
    mask_count = base_jwstcatalog.get_count_mask(err=0.1)
    mask_multi = base_jwstcatalog.get_multi_detection_mask()

    # Combine Masks
    mask = np.logical_and(mask_qf, mask_count)
    mask = np.logical_and(mask, mask_multi)

    cat_use = JWSTCatalog(basetable[mask])
    return cat_use

def make_cat_basic(basepath='/orange/adamginsburg/jwst/cloudc/'):
    # Open catalog file
    cat_fn = f'{basepath}/catalogs/basic_merged_indivexp_photometry_tables_merged.fits'
    basetable = Table.read(cat_fn)
    base_jwstcatalog = JWSTCatalog(basetable)

    mask_qf = base_jwstcatalog.get_qf_mask(0.4)
    mask_count = base_jwstcatalog.get_count_mask(err=0.05)
    mask_multi = base_jwstcatalog.get_multi_detection_mask()

    # Combine Masks
    mask = np.logical_and(mask_qf, mask_count)
    mask = np.logical_and(mask, mask_multi)

    cat_use = JWSTCatalog(basetable[mask])

    return cat_use

def make_cat_refined(basepath='/orange/adamginsburg/jwst/cloudc/'):
    # Open catalog file
    cat_fn = f'{basepath}/catalogs/basic_merged_indivexp_photometry_tables_merged.fits'
    basetable = Table.read(cat_fn)

    # Create JWSTCatalog object
    base_jwstcatalog = JWSTCatalog(basetable)

    # Mask for quality factor
    mask_qf = base_jwstcatalog.get_qf_mask(0.4)

    # Mask for count
    mask_count = base_jwstcatalog.get_count_mask()

    # Mask for bad bright stars
    mask_brights = base_jwstcatalog.get_brights_mask()

    # Mask for detections in more than one band
    mask_multi = base_jwstcatalog.get_multi_detection_mask()

    # Mask for detection in all filters
    mask_all_filters = base_jwstcatalog.get_all_filters_mask()

    # Combine Masks
    mask = np.logical_and(mask_qf, mask_count)
    mask = np.logical_and(mask, mask_brights)
    mask = np.logical_and(mask, mask_multi)
    mask = np.logical_and(mask, mask_all_filters)

    # Return catalog with quality factor mask
    cat_use = JWSTCatalog(basetable[mask])
    return cat_use

def make_cat_raw(basepath='/orange/adamginsburg/jwst/cloudc/'):
    cat_fn = f'{basepath}/catalogs/basic_merged_indivexp_photometry_tables_merged.fits'
    basetable = Table.read(cat_fn)
    base_jwstcatalog = JWSTCatalog(basetable)
    return base_jwstcatalog

def make_brick_cat():
    #basepath = '/orange/adamginsburg/jwst/brick/'
    # /orange/adamginsburg/jwst/brick/catalogs/iterative_merged_indivexp_photometry_tables_merged_qualcuts_oksep2221.fits
    cat_fn = '/orange/adamginsburg/jwst/brick/catalogs/final/basic_merged_indivexp_photometry_tables_merged_qualcuts_oksep2221.fits'
    #cat_fn = '/orange/adamginsburg/jwst/brick/catalogs/iterative_merged_indivexp_photometry_tables_merged_qualcuts_oksep2221.fits'
    print(f"Reading {cat_fn}")
    basetable = Table.read(cat_fn)

    # Create JWSTCatalog object
    base_jwstcatalog = JWSTCatalog(basetable)

    # Mask for quality factor
    mask_qf = base_jwstcatalog.get_qf_mask(0.4)

    # Mask for count
    mask_count = base_jwstcatalog.get_count_mask()

    # Mask for bad bright stars
    mask_brights = base_jwstcatalog.get_brights_mask()

    # Mask for detections in more than one band
    mask_multi = base_jwstcatalog.get_multi_detection_mask()

    # Combine Masks
    mask = np.logical_and(mask_qf, mask_count)
    mask = np.logical_and(mask, mask_brights)
    mask = np.logical_and(mask, mask_multi)

    # Return catalog with quality factor mask
    cat_use = JWSTCatalog(basetable[mask])
    return cat_use

def avg_Av(cat, ext=CT06_MWGC()):
    # F182M - F212N
    Av_182212 = cat.get_Av('F182M', 'F212N', ext=ext)
    # F182M - F410M
    #Av_182410 = cat.get_Av('F182M', 'F410M', ext=ext)
    # F182M - F405N 
    Av_182405 = cat.get_Av('F182M', 'F405N', ext=ext)
    # F187N - F212N 
    Av_187212 = cat.get_Av('F187N', 'F212N', ext=ext)
    # F187N - F410M
    #Av_187410 = cat.get_Av('F187N', 'F410M', ext=ext)
    # F187N - F405N
    Av_187405 = cat.get_Av('F187N', 'F405N', ext=ext)
    # F212N - F410M
    #Av_212410 = cat.get_Av('F212N', 'F410M', ext=ext)
    # F212N - F405N
    Av_212405 = cat.get_Av('F212N', 'F405N', ext=ext)

    Avs = np.array([Av_182212, Av_182405, Av_187212, Av_187405, Av_212405])
    avg_Av = np.nanmean(Avs, axis=0)
    return avg_Av

def get_rc_sel_mask(cat):
    x = np.linspace(0, 2.5, 10)
    
    x0 = 0.52
    mask_x0_left = cat.color('f182m', 'f212n') > x0

    y0 = 14.8
    mask_above_y0 = cat.band('f182m') > y0
    mask_rc = mask_above_y0 & mask_x0_left

    pt1 = (0.5, 14.3)
    pt2 = (2.0, 20.)
    y1 = (pt2[1] - pt1[1]) / (pt2[0] - pt1[0]) * (x - pt1[0]) + pt1[1]
    mask_below_y1 = cat.band('f182m') > ( (pt2[1] - pt1[1]) / (pt2[0] - pt1[0]) * (cat.color('f182m', 'f212n') - pt1[0]) + pt1[1] )
    mask_rc = mask_below_y1 & mask_rc

    pt1 = (0.5, 15.5)
    pt2 = (2.0, 20.9)
    y2 = (pt2[1] - pt1[1]) / (pt2[0] - pt1[0]) * (x - pt1[0]) + pt1[1]
    mask_above_y2 = cat.band('f182m') < ( (pt2[1] - pt1[1]) / (pt2[0] - pt1[0]) * (cat.color('f182m', 'f212n') - pt1[0]) + pt1[1] )
    mask_rc = mask_rc & mask_above_y2

    return mask_rc

def plot_extinction_vector(band1, band2, band3, band4, ax=None, ext=CT06_MWLoc(), scale=200, start=(0,0), color='k', head_width=0.1, **kwargs):
    if ax is None:
        ax = plt.gca()
    w1 = int(band1[1:-1])/100*u.um
    w2 = int(band2[1:-1])/100*u.um
    w3 = int(band3[1:-1])/100*u.um
    w4 = int(band4[1:-1])/100*u.um
    e_1 = ext(w1) * scale
    e_2 = ext(w2) * scale
    e_3 = ext(w3) * scale
    e_4 = ext(w4) * scale
    #ax.arrow(start[0], start[1], e_1-e_2, e_3-e_4, color=color, head_width=head_width, label=f'$A_V={scale}$', **kwargs)
    ax.annotate("", xytext=start, xy=(start[0] + e_1 - e_2, start[1] + e_3 - e_4),
                arrowprops=dict(arrowstyle="->", color=color, lw=2, **kwargs),
                label=f'$A_V={scale}$')