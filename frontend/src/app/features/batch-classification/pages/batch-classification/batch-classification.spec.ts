import { ComponentFixture, TestBed } from '@angular/core/testing';

import { BatchClassification } from './batch-classification';

describe('BatchClassification', () => {
  let component: BatchClassification;
  let fixture: ComponentFixture<BatchClassification>;

  beforeEach(async () => {
    await TestBed.configureTestingModule({
      imports: [BatchClassification],
    }).compileComponents();

    fixture = TestBed.createComponent(BatchClassification);
    component = fixture.componentInstance;
    await fixture.whenStable();
  });

  it('should create', () => {
    expect(component).toBeTruthy();
  });
});
