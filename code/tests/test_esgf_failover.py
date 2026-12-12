"""ESGF chunk handling: group time-chunks (not replicas), filter to 2015-2100, rank replicas."""
from mangrove.download.manual.cmip6_esgf import _chunks_overlapping, _chunk_overlaps, _rank_url


def _doc(host, fname):
    return {"title": fname, "url": [f"http://{host}/thredds/x/{fname}|application/netcdf|HTTPServer"]}


def test_chunk_time_overlap_filter():
    assert _chunk_overlaps("zos_Omon_X_ssp585_gn_201501-203412.nc", 2015, 2100)
    assert _chunk_overlaps("zos_Omon_X_ssp585_gn_209501-210012.nc", 2015, 2100)
    assert not _chunk_overlaps("tos_Omon_X_ssp585_gn_210101-230012.nc", 2015, 2100)  # extension dropped
    assert _chunk_overlaps("zostoga_Omon_X_ssp585_single.nc", 2015, 2100)            # no range -> kept


def test_chunks_grouped_filtered_and_replica_ranked():
    docs = [
        _doc("esgf-data04.diasjp.net", "zos_201501-203412.nc"),   # dead-node replica of chunk A
        _doc("aims3.llnl.gov", "zos_201501-203412.nc"),           # good replica of chunk A
        _doc("aims3.llnl.gov", "zos_203501-205412.nc"),           # chunk B
        _doc("aims3.llnl.gov", "zos_210101-230012.nc"),           # extension chunk -> dropped
    ]
    chunks = _chunks_overlapping(docs, 2015, 2100)
    assert set(chunks) == {"zos_201501-203412.nc", "zos_203501-205412.nc"}   # extension excluded
    repl = chunks["zos_201501-203412.nc"]
    assert "aims3.llnl.gov" in repl[0]                       # good replica kept
    assert all("diasjp" not in u for u in repl)             # dead node excluded entirely


def test_mixed_grid_collapses_to_one_grid():
    # GFDL-style: same time-chunks published on both gn (native) and gr (regridded) -> keep ONE grid
    docs = [
        _doc("aims3.llnl.gov", "zos_Omon_GFDL-ESM4_ssp126_r1i1p1f1_gn_201501-203412.nc"),
        _doc("aims3.llnl.gov", "zos_Omon_GFDL-ESM4_ssp126_r1i1p1f1_gr_201501-203412.nc"),
        _doc("aims3.llnl.gov", "zos_Omon_GFDL-ESM4_ssp126_r1i1p1f1_gn_203501-205412.nc"),
        _doc("aims3.llnl.gov", "zos_Omon_GFDL-ESM4_ssp126_r1i1p1f1_gr_203501-205412.nc"),
    ]
    chunks = _chunks_overlapping(docs, 2015, 2100)
    grids = {f.split("_r1i1p1f1_")[1].split("_")[0] for f in chunks}
    assert grids == {"gr"}                       # regular grid preferred, native dropped
    assert len(chunks) == 2                       # one per time-range, single grid


def test_rank_url_orders_dead_node_last():
    assert _rank_url("http://aims3.llnl.gov/x") < _rank_url("http://random-node.org/x")
    assert _rank_url("http://random-node.org/x") < _rank_url("http://esgf-data04.diasjp.net/x")
