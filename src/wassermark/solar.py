"""One computed illustration of solstice day length. No numbers enter the watermark."""
from math import acos,cos,degrees,radians,tan
from . import cities


def hours(latitude,month):
    """NOAA hour angle with a fixed solstice declination and conventional refraction."""
    if month not in (6,12) or not -64<=latitude<=64:
        raise ValueError("This approximation is for June or December at low to middle latitudes")
    delta=radians(23.44 if month==6 else -23.44)
    phi=radians(latitude)
    angle=acos(cos(radians(90.833))/(cos(phi)*cos(delta))-tan(phi)*tan(delta))
    return 2*degrees(angle)/15


def example(ids,month):
    """Two northern and two southern illustrations. The first pair always has longer days."""
    if len(set(ids))!=4 or len(ids)!=4 or not all(0<=i<cities.COUNT for i in ids):
        raise ValueError("Expected four different places")
    places=[cities.vocabulary()[0][i] for i in ids]
    if any((x['lat']>0)!=(j<2) for j,x in enumerate(places)):
        raise ValueError("Expected a northern pair followed by a southern pair")
    a,b,c,d=[(r["names"][0],hours(r["lat"],month)) for r in places]
    if month==12:
        a,b,c,d=c,d,a,b
    long,short=("north","south") if month==6 else ("south","north")
    date="June" if month==6 else "December"
    return (f"At the {date} solstice, a simple model gives about {a[1]:.1f} hours of daylight in "
            f"{a[0]} and {b[1]:.1f} in {b[0]}, both {long} of the equator. "
            f"On the same day {short} of the equator, the estimates are {c[1]:.1f} hours in {c[0]} "
            f"and {d[1]:.1f} in {d[0]}.")
