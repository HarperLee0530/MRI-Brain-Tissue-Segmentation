from src.data.verify_alignment import expected_padding,verify

def test_documented_padding_and_original_labels():
    assert expected_padding(-4,-1)==-2
    assert expected_padding(2,0)==3
    result=verify()
    assert result['status']=='verified' and len(result['subjects'])==20
    assert all(row['exact_voxel_match'] for row in result['subjects'])
    assert sum(row['cropped_original_tissue_voxels'] for row in result['subjects'])==1071
