import types
import unittest

import numpy as np

from fgcm.fgcmUtilities import computeCCDSecZenith

LATITUDE = np.radians(-30.24)
# Offsets of the centers of the CCDs in a camera that is not rotated, in degrees.
X = np.array([-1.5, 0.0, 1.5, -1.5, 1.5, 0.3])
Y = np.array([-1.0, 0.0, -1.0, 1.0, 1.0, 1.7])


def project(orientation):
    """Return the offsets from a boresight on the equator."""
    angle = np.radians(orientation)
    offsets = np.zeros(X.size, dtype=[('delta_ra_cent', 'f8'), ('delta_dec_cent', 'f8')])
    offsets['delta_ra_cent'] = X*np.cos(angle) - Y*np.sin(angle)
    offsets['delta_dec_cent'] = X*np.sin(angle) + Y*np.cos(angle)
    return offsets


def secZenith(orientation, ha, dec, ccd):
    """Compute the secant of the zenith distance with the distance and the
    position angle of a CCD.
    """
    offsets = project(orientation)[ccd]
    a, d = np.radians(offsets['delta_ra_cent']), np.radians(offsets['delta_dec_cent'])
    distance = np.arccos(np.cos(a)*np.cos(d))
    angle = np.arctan2(np.sin(a)*np.cos(d), np.sin(d))
    sinDec = np.sin(dec)*np.cos(distance) + np.cos(dec)*np.sin(distance)*np.cos(angle)
    deltaRA = np.arctan2(np.sin(angle)*np.sin(distance)*np.cos(dec),
                         np.cos(distance) - np.sin(dec)*sinDec)
    cosDec = np.sqrt(1.0 - sinDec**2)
    return 1.0/(sinDec*np.sin(LATITUDE) + cosDec*np.cos(LATITUDE)*np.cos(ha - deltaRA))


class SecZenithTestCase(unittest.TestCase):
    """Test the airmass at the centers of CCDs."""

    def setUp(self):
        self.pars = types.SimpleNamespace(
            expTelRot=np.array([0.0, 90.0, 215.0, 90.0]),
            expTelHA=np.radians([20.0, -35.0, 10.0, 45.0]),
            expTelDec=np.radians([-5.0, -60.0, -85.0, 15.0]),
            sinLatitude=np.sin(LATITUDE),
            cosLatitude=np.cos(LATITUDE),
        )

    def check(self, expIndex, ccdIndex):
        result = computeCCDSecZenith(project, self.pars, expIndex, ccdIndex)
        for value, exp, ccd in zip(result, expIndex, ccdIndex):
            with self.subTest(exp=exp, ccd=ccd):
                expected = secZenith(self.pars.expTelRot[exp], self.pars.expTelHA[exp],
                                     self.pars.expTelDec[exp], ccd)
                self.assertAlmostEqual(value, expected, places=10)

    def testAllPairs(self):
        nExp = self.pars.expTelRot.size
        self.check(np.repeat(np.arange(nExp), X.size), np.tile(np.arange(X.size), nExp))

    def testSomePairs(self):
        self.check(np.array([2, 0, 3, 2, 1]), np.array([4, 5, 0, 1, 3]))


if __name__ == '__main__':
    unittest.main()
